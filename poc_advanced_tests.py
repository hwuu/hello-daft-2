"""
PoC 进阶验证：分布式场景模拟
==============================

在 poc_columnar_append.py 验证了 Lance 列追加的基本能力后，
本脚本进一步验证三个分布式场景下的关键问题：

验证三：多线程并行 merge_columns（模拟 Ray Worker 并发）
  - 多个线程同时对不同 Fragment 执行 merge_columns
  - 验证并发写入不会互相干扰
  - 验证最终 commit 能正确合并所有并发结果

验证四：写入中断后的数据完整性
  - 模拟部分 Fragment 的 merge_columns 成功、部分失败
  - 验证不 commit 的情况下，原表数据完全不受影响
  - 验证 Lance 的原子性保证：要么全部生效，要么全部不生效

验证五：版本冲突处理
  - 在执行 add_columns 期间，另一个进程对主表做了 append 操作
  - 验证 commit 时的版本冲突检测
  - 探索冲突的解决策略
"""

import os
import shutil
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow as pa
import lance


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lance_data")
PARALLEL_PATH = os.path.join(DATASET_DIR, "parallel_test")
INTERRUPT_PATH = os.path.join(DATASET_DIR, "interrupt_test")
CONFLICT_PATH = os.path.join(DATASET_DIR, "conflict_test")


# ---------------------------------------------------------------------------
# 工具函数（复用 poc_columnar_append.py 中的逻辑）
# ---------------------------------------------------------------------------

def cleanup(path):
    """清理指定目录。"""
    if os.path.exists(path):
        shutil.rmtree(path)


def compute_embedding_udf(batch: pa.RecordBatch) -> pa.RecordBatch:
    """
    模拟 Embedding 计算的 UDF。
    计算逻辑: embedding = [id * 0.1] * 8
    """
    ids = batch.column("id").to_pylist()
    embeddings = pa.array(
        [[float(i) * 0.1] * 8 for i in ids],
        type=pa.list_(pa.float32(), 8),
    )
    return pa.record_batch([embeddings], ["embedding"])


def create_multi_fragment_dataset(path, num_batches=4, rows_per_batch=3000):
    """
    创建一个包含多个 Fragment 的数据集。
    每批 append 产生一个独立的 Fragment。
    返回: LanceDataset 对象
    """
    cleanup(path)
    for batch_idx in range(num_batches):
        start_id = batch_idx * rows_per_batch
        ids = pa.array(range(start_id, start_id + rows_per_batch), type=pa.int64())
        blobs = pa.array(
            [os.urandom(4096) for _ in range(rows_per_batch)], type=pa.binary()
        )
        table = pa.table({"id": ids, "blob": blobs})
        mode = "create" if batch_idx == 0 else "append"
        ds = lance.write_dataset(table, path, mode=mode)
    return ds


def verify_alignment(ds, tolerance=1e-2):
    """验证 embedding 列与 id 列的行对齐正确性。"""
    table = ds.to_table(columns=["id", "embedding"])
    ids = table.column("id").to_pylist()
    embeddings = table.column("embedding").to_pylist()

    mismatches = 0
    for i in range(len(ids)):
        expected = [float(ids[i]) * 0.1] * 8
        actual = embeddings[i]
        if any(abs(a - e) > tolerance for a, e in zip(actual, expected)):
            mismatches += 1

    return mismatches, len(ids)


# ---------------------------------------------------------------------------
# 验证三：多线程并行 merge_columns（模拟 Ray Worker 并发）
# ---------------------------------------------------------------------------

def test_parallel_merge():
    """
    验证场景：多线程并行 merge_columns

    在真实的 Ray 集群中，每个 Worker 会独立处理一个 Fragment 的 merge_columns。
    这里用 ThreadPoolExecutor 模拟这种并发模式。

    验证重点：
      - 多个线程同时对不同 Fragment 调用 merge_columns，互不干扰
      - 每个线程独立生成新列的物理文件
      - 所有线程完成后，Driver 端统一 commit
      - 最终数据完整且行对齐正确

    这模拟了需求文档中"阶段二"的核心逻辑：
      Driver 分配 Fragment -> Worker 并行 merge_columns -> Driver 统一 commit
    """
    print("=" * 70)
    print("验证三：多线程并行 merge_columns（模拟 Ray Worker 并发）")
    print("=" * 70)

    # --- 1. 创建多 Fragment 数据集 ---
    print("\n[1/4] 创建数据集 (4 个 Fragment, 每个 3000 行)")
    ds = create_multi_fragment_dataset(PARALLEL_PATH)
    fragments = ds.get_fragments()
    print(f"  总行数: {ds.count_rows()}, Fragment 数: {len(fragments)}")

    # --- 2. 并行执行 merge_columns ---
    print("\n[2/4] 启动 4 个线程并行执行 merge_columns")

    # 用于收集每个线程的结果
    results = {}  # fragment_id -> (new_meta, schema, thread_name, elapsed)
    lock = threading.Lock()

    def worker(frag):
        """
        模拟一个 Ray Worker 的工作：
        读取分配给自己的 Fragment，计算新列，写出物理文件。
        """
        thread_name = threading.current_thread().name
        t0 = time.time()

        # merge_columns: 只读 id 列，生成 embedding 列
        new_meta, schema = frag.merge_columns(
            compute_embedding_udf, columns=["id"]
        )

        elapsed = time.time() - t0
        with lock:
            results[frag.fragment_id] = (new_meta, schema, thread_name, elapsed)
        return frag.fragment_id

    # 用 4 个线程并行处理 4 个 Fragment
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="Worker") as executor:
        futures = {executor.submit(worker, frag): frag for frag in fragments}
        for future in as_completed(futures):
            frag_id = future.result()
            meta, _, thread_name, elapsed = results[frag_id]
            print(f"  Fragment {frag_id} 完成 (线程: {thread_name}, 耗时: {elapsed:.3f}s)")

    total_elapsed = time.time() - t0
    print(f"  全部完成, 总耗时: {total_elapsed:.3f}s")

    # --- 3. Driver 端统一 commit ---
    print("\n[3/4] Driver 端统一 commit")
    new_fragment_metas = []
    new_schema = None
    for frag_id in sorted(results.keys()):
        meta, schema, _, _ = results[frag_id]
        new_fragment_metas.append(meta)
        new_schema = schema

    operation = lance.LanceOperation.Merge(new_fragment_metas, new_schema)
    ds2 = lance.LanceDataset.commit(PARALLEL_PATH, operation, read_version=ds.version)
    print(f"  新版本: {ds2.version}, 行数: {ds2.count_rows()}")
    print(f"  Schema: {ds2.schema}")

    # --- 4. 验证正确性 ---
    print("\n[4/4] 验证行对齐")
    mismatches, total = verify_alignment(ds2)
    if mismatches == 0:
        print(f"  全部 {total} 行对齐正确!")
    else:
        print(f"  发现 {mismatches}/{total} 行不匹配!")

    ok = mismatches == 0
    print(f"\n  结论: 多线程并行 merge_columns {'通过' if ok else '失败'}")
    return ok


# ---------------------------------------------------------------------------
# 验证四：写入中断后的数据完整性
# ---------------------------------------------------------------------------

def test_interrupt_safety():
    """
    验证场景：写入中断后的数据完整性

    模拟情况：4 个 Fragment 中，前 2 个成功执行了 merge_columns，
    后 2 个"失败"了（模拟 Worker 崩溃）。

    验证重点：
      - 如果不执行 commit，原表数据完全不受影响
      - 即使磁盘上已经生成了部分新列文件，只要没有 commit，
        这些文件对原表来说是"不可见"的
      - 这就是 Lance 的原子性保证：Manifest 不更新 = 变更不生效

    这对应需求文档中"阶段三"的回滚需求：
      "若部分 Worker 失败，需能够回滚元数据状态"
      实际上 Lance 天然支持——不 commit 就等于回滚。
    """
    print("\n" + "=" * 70)
    print("验证四：写入中断后的数据完整性")
    print("=" * 70)

    # --- 1. 创建数据集 ---
    print("\n[1/4] 创建数据集 (4 个 Fragment)")
    ds = create_multi_fragment_dataset(INTERRUPT_PATH)
    fragments = ds.get_fragments()
    original_version = ds.version
    original_row_count = ds.count_rows()
    original_schema = ds.schema
    print(f"  版本: {original_version}, 行数: {original_row_count}")
    print(f"  Schema: {original_schema}")

    # --- 2. 部分 Fragment 执行 merge_columns，部分"失败" ---
    print("\n[2/4] 模拟部分写入：前 2 个 Fragment 成功，后 2 个失败")
    partial_results = []
    for i, frag in enumerate(fragments):
        if i < 2:
            # 成功：执行 merge_columns，生成新列文件
            new_meta, schema = frag.merge_columns(
                compute_embedding_udf, columns=["id"]
            )
            partial_results.append((new_meta, schema))
            print(f"  Fragment {frag.fragment_id}: merge_columns 成功")
        else:
            # 失败：模拟 Worker 崩溃，什么都不做
            print(f"  Fragment {frag.fragment_id}: 模拟失败（Worker 崩溃）")

    print(f"  成功: {len(partial_results)}/{len(fragments)}")

    # --- 3. 不执行 commit，验证原表不受影响 ---
    print("\n[3/4] 不执行 commit，验证原表完整性")
    # 重新打开数据集，检查是否和之前一样
    ds_check = lance.dataset(INTERRUPT_PATH)
    print(f"  当前版本: {ds_check.version} (应为 {original_version})")
    print(f"  当前行数: {ds_check.count_rows()} (应为 {original_row_count})")
    print(f"  当前 Schema: {ds_check.schema}")

    version_ok = ds_check.version == original_version
    rows_ok = ds_check.count_rows() == original_row_count
    schema_ok = ds_check.schema == original_schema

    print(f"  版本一致: {'是' if version_ok else '否'}")
    print(f"  行数一致: {'是' if rows_ok else '否'}")
    print(f"  Schema 一致: {'是' if schema_ok else '否'}")

    # --- 4. 验证原始数据可正常读取 ---
    print("\n[4/4] 验证原始数据可正常读取")
    sample = ds_check.to_table(columns=["id"], limit=5)
    print(f"  前 5 行 id: {sample.column('id').to_pylist()}")

    # 确认没有 embedding 列
    has_embedding = "embedding" in [f.name for f in ds_check.schema]
    print(f"  是否存在 embedding 列: {has_embedding} (应为 False)")

    ok = version_ok and rows_ok and schema_ok and not has_embedding
    print(f"\n  结论: 中断后数据完整性 {'通过' if ok else '失败'}")
    print(f"  说明: Lance 的原子性保证——不 commit 就等于自动回滚，")
    print(f"        磁盘上的孤立文件不影响数据一致性。")
    return ok


# ---------------------------------------------------------------------------
# 验证五：版本冲突处理
# ---------------------------------------------------------------------------

def test_version_conflict():
    """
    验证场景：版本冲突

    模拟情况：
      1. 读取表的版本 V，开始对所有 Fragment 执行 merge_columns
      2. 在 merge_columns 执行期间，另一个"进程"对表做了 append 操作，
         表的版本变成了 V+1
      3. 尝试用 read_version=V 来 commit merge 结果

    验证重点：
      - Lance 的 commit 是否能检测到版本冲突？
      - Merge 操作（加列）和 Append 操作（加行）是否兼容？
      - 如果兼容，Lance 会自动重试并合并；如果不兼容，会报错

    这对应需求文档中的关键挑战：
      "如果在执行 add_columns 期间主表发生了其他 append 操作，如何处理版本并发？"
    """
    print("\n" + "=" * 70)
    print("验证五：版本冲突处理")
    print("=" * 70)

    # --- 1. 创建数据集 ---
    print("\n[1/5] 创建数据集 (4 个 Fragment, 每个 3000 行)")
    ds = create_multi_fragment_dataset(CONFLICT_PATH)
    base_version = ds.version
    base_rows = ds.count_rows()
    print(f"  版本: {base_version}, 行数: {base_rows}")

    # --- 2. 基于当前版本执行 merge_columns ---
    print(f"\n[2/5] 基于版本 {base_version} 执行 merge_columns")
    fragments = ds.get_fragments()
    new_fragment_metas = []
    new_schema = None
    for frag in fragments:
        new_meta, schema = frag.merge_columns(
            compute_embedding_udf, columns=["id"]
        )
        new_fragment_metas.append(new_meta)
        new_schema = schema
    print(f"  所有 {len(fragments)} 个 Fragment 的 merge_columns 完成")

    # --- 3. 模拟并发：在 commit 之前，另一个进程 append 了新行 ---
    print("\n[3/5] 模拟并发：另一个进程 append 新行")
    new_ids = pa.array(range(12000, 13000), type=pa.int64())
    new_blobs = pa.array([os.urandom(4096) for _ in range(1000)], type=pa.binary())
    new_table = pa.table({"id": new_ids, "blob": new_blobs})
    ds_after_append = lance.write_dataset(new_table, CONFLICT_PATH, mode="append")
    print(f"  append 后版本: {ds_after_append.version}, 行数: {ds_after_append.count_rows()}")
    print(f"  新增 1000 行 (id 12000-12999), 产生新 Fragment")

    # --- 4. 尝试用旧版本号 commit merge 结果 ---
    print(f"\n[4/5] 尝试用 read_version={base_version} commit Merge 操作")
    print(f"  当前表版本已经是 {ds_after_append.version}，存在版本差异")

    operation = lance.LanceOperation.Merge(new_fragment_metas, new_schema)
    try:
        ds_merged = lance.LanceDataset.commit(
            CONFLICT_PATH, operation, read_version=base_version
        )
        # 如果成功，说明 Lance 能自动处理 Merge + Append 的兼容冲突
        print(f"  commit 成功! 新版本: {ds_merged.version}")
        print(f"  行数: {ds_merged.count_rows()}")
        print(f"  Schema: {ds_merged.schema}")

        # 检查：原来的 12000 行应该有 embedding，新 append 的 1000 行可能没有
        has_embedding = "embedding" in [f.name for f in ds_merged.schema]
        print(f"  Schema 包含 embedding: {has_embedding}")

        conflict_resolved = True

    except Exception as e:
        # 如果失败，说明 Lance 检测到了不兼容的版本冲突
        print(f"  commit 失败（版本冲突）: {type(e).__name__}: {e}")
        conflict_resolved = False

    # --- 5. 分析结果 ---
    print(f"\n[5/5] 结果分析")
    if conflict_resolved:
        print("  Lance 自动解决了 Merge + Append 的版本冲突。")
        print("  这意味着：在执行 add_columns 期间，即使有其他进程 append 了新行，")
        print("  Lance 也能正确合并两个操作。")

        # 进一步验证：原来的行是否有 embedding，新行是否也有
        ds_final = lance.dataset(CONFLICT_PATH)
        print(f"\n  最终状态: 版本 {ds_final.version}, {ds_final.count_rows()} 行")

        # 检查原始行的 embedding
        original_sample = ds_final.to_table(
            columns=["id", "embedding"],
            filter="id < 12000",
        )
        original_ids = original_sample.column("id").to_pylist()
        original_embs = original_sample.column("embedding").to_pylist()
        original_has_emb = all(e is not None for e in original_embs)
        print(f"  原始行 (id<12000): {len(original_ids)} 行, 有 embedding: {original_has_emb}")

        # 检查新 append 行的 embedding
        new_sample = ds_final.to_table(
            columns=["id", "embedding"],
            filter="id >= 12000",
        )
        new_ids = new_sample.column("id").to_pylist()
        new_embs = new_sample.column("embedding").to_pylist()
        new_has_emb = any(e is not None for e in new_embs)
        print(f"  新增行 (id>=12000): {len(new_ids)} 行, 有 embedding: {new_has_emb}")

        if not new_has_emb:
            print("  注意: 新 append 的行没有 embedding 列值（为 null），")
            print("  这是预期行为——它们不在 merge_columns 的处理范围内。")
            print("  后续可以单独对这些新 Fragment 再执行一次 merge_columns。")
    else:
        print("  Lance 拒绝了冲突的 commit。")
        print("  需要重新基于最新版本执行 merge_columns 后再 commit。")
        print("  这是一种保守但安全的策略。")

    print(f"\n  结论: 版本冲突场景验证完成")
    return True


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main():
    os.makedirs(DATASET_DIR, exist_ok=True)

    print("Lance Columnar Append PoC - 进阶验证")
    print(f"Lance 版本: {lance.__version__}")
    print(f"数据目录: {DATASET_DIR}")
    print()

    ok3 = test_parallel_merge()
    ok4 = test_interrupt_safety()
    ok5 = test_version_conflict()

    # 最终结论
    print("\n" + "=" * 70)
    print("进阶验证总结")
    print("=" * 70)
    print(f"  验证三（多线程并行）: {'通过' if ok3 else '失败'}")
    print(f"  验证四（中断安全性）: {'通过' if ok4 else '失败'}")
    print(f"  验证五（版本冲突）  : 完成")
    print()
    if ok3 and ok4:
        print("  关键结论:")
        print("  1. merge_columns 可以安全地并行执行，适合 Ray Worker 并发")
        print("  2. 不 commit = 自动回滚，Lance 天然保证原子性")
        print("  3. 版本冲突的处理策略已明确，可据此设计重试逻辑")


if __name__ == "__main__":
    main()
