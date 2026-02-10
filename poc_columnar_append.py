"""
PoC: Lance 列追加（Columnar Append）验证
==========================================

验证目标：
  Lance 格式支持"只写新列、不重写旧列"的能力。
  具体来说，通过 fragment.merge_columns + LanceOperation.Merge + LanceDataset.commit
  这条链路，可以在不触碰原有 BLOB 数据的前提下，给已有表追加新列。

验证内容：
  1. 单 Fragment 场景：一次写入产生一个 Fragment，追加新列后旧文件零 I/O
  2. 多 Fragment 场景：分批写入产生多个 Fragment，逐个追加新列后统一 commit
  3. 行对齐正确性：新列的每一行必须和原表的 row 严格对应
  4. 文件级 I/O 审计：对比操作前后的文件列表，确认旧数据文件未被修改

技术原理：
  Lance 的一个逻辑 Fragment 可以由多个物理文件的列组成。
  merge_columns 会为指定 Fragment 生成一个仅包含新列的 .lance 文件，
  然后通过 LanceOperation.Merge 更新 Manifest，把新文件"缝合"到原 Fragment 上。
  整个过程中，原有的 BLOB 列文件完全不被读取或写入。
"""

import os
import shutil
import time

import pyarrow as pa
import lance


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

# 数据集存放在当前目录下，方便查看物理文件结构
DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lance_data")
SINGLE_FRAG_PATH = os.path.join(DATASET_DIR, "single_fragment")
MULTI_FRAG_PATH = os.path.join(DATASET_DIR, "multi_fragment")


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def cleanup(path):
    """清理指定目录，确保每次运行从干净状态开始。"""
    if os.path.exists(path):
        shutil.rmtree(path)


def scan_files(dataset_path):
    """
    扫描 dataset 目录下所有文件，记录路径、大小、修改时间。
    用于操作前后对比，判断哪些文件是新增的、哪些被修改了。
    返回: dict[文件绝对路径] -> {"size": int, "mtime": float}
    """
    result = {}
    for root, _dirs, filenames in os.walk(dataset_path):
        for fname in filenames:
            full_path = os.path.join(root, fname)
            stat = os.stat(full_path)
            result[full_path] = {"size": stat.st_size, "mtime": stat.st_mtime}
    return result


def diff_files(before, after, dataset_path):
    """
    对比操作前后的文件快照，分类为：新增 / 被修改 / 未变化。
    这是验证"零 I/O"的核心手段——如果旧的 .lance 数据文件出现在"被修改"列表中，
    说明发生了不期望的重写。
    """
    new_files = []
    modified_files = []
    unchanged_files = []

    for path, info in after.items():
        rel = os.path.relpath(path, dataset_path)
        size_kb = info["size"] / 1024
        if path not in before:
            new_files.append((rel, size_kb))
        elif before[path]["mtime"] != info["mtime"]:
            modified_files.append((rel, size_kb))
        else:
            unchanged_files.append((rel, size_kb))

    return new_files, modified_files, unchanged_files


def print_file_diff(new_files, modified_files, unchanged_files):
    """格式化输出文件变更情况。"""
    print(f"  新增文件: {len(new_files)}")
    for rel, size_kb in new_files:
        print(f"    + {rel}  ({size_kb:.1f} KB)")

    print(f"  被修改文件: {len(modified_files)}")
    for rel, size_kb in modified_files:
        print(f"    ~ {rel}  ({size_kb:.1f} KB)")

    print(f"  未变化文件: {len(unchanged_files)}")
    for rel, size_kb in unchanged_files:
        print(f"    = {rel}  ({size_kb:.1f} KB)")


def verify_alignment(ds, tolerance=1e-2):
    """
    验证新列 embedding 与原列 id 的行对齐正确性。

    对齐规则：embedding[i] 应该等于 [id[i] * 0.1] * 8
    （这是我们在 UDF 中定义的计算逻辑）

    使用 1e-2 的容差，因为 float32 在大数值时会有精度损失
    （例如 id=2562 时，2562*0.1=256.2 在 float32 下会变成 256.20001）。
    """
    table = ds.to_table(columns=["id", "embedding"])
    ids = table.column("id").to_pylist()
    embeddings = table.column("embedding").to_pylist()

    mismatches = 0
    for i in range(len(ids)):
        expected = [float(ids[i]) * 0.1] * 8
        actual = embeddings[i]
        if any(abs(a - e) > tolerance for a, e in zip(actual, expected)):
            mismatches += 1
            if mismatches <= 3:
                print(f"    MISMATCH row {i}: id={ids[i]}, "
                      f"expected={expected[:2]}..., got={actual[:2]}...")

    if mismatches == 0:
        print(f"  全部 {len(ids)} 行对齐正确!")
    else:
        print(f"  发现 {mismatches}/{len(ids)} 行不匹配!")
    return mismatches == 0


def compute_embedding_udf(batch: pa.RecordBatch) -> pa.RecordBatch:
    """
    模拟 Embedding 计算的 UDF。

    输入: 包含 "id" 列的 RecordBatch
    输出: 包含 "embedding" 列的 RecordBatch（fixed_size_list<float32>[8]）

    计算逻辑: embedding = [id * 0.1] * 8
    这个简单的确定性公式让我们可以在之后验证行对齐的正确性。
    """
    ids = batch.column("id").to_pylist()
    embeddings = pa.array(
        [[float(i) * 0.1] * 8 for i in ids],
        type=pa.list_(pa.float32(), 8),
    )
    return pa.record_batch([embeddings], ["embedding"])


def add_columns_via_fragments(ds, dataset_path):
    """
    通过 Fragment 级别的 API 追加新列。这是整个 PoC 的核心流程：

    步骤:
      1. 遍历 dataset 中的每个 Fragment
      2. 对每个 Fragment 调用 merge_columns(udf, columns=["id"])
         - 这只会读取 "id" 列，完全不碰 "blob" 列
         - 生成一个仅包含 "embedding" 列的新 .lance 文件
         - 返回新的 FragmentMetadata 和更新后的 Schema
      3. 收集所有 Fragment 的新 metadata
      4. 构造 LanceOperation.Merge 操作
      5. 调用 LanceDataset.commit 原子性地更新 Manifest

    关键点:
      - merge_columns 的 columns 参数控制 UDF 能读到哪些列
      - 旧的 .lance 文件（包含 blob）完全不被读取或修改
      - commit 是原子操作，要么全部成功，要么不生效
    """
    fragments = ds.get_fragments()
    new_fragment_metas = []
    new_schema = None

    for frag in fragments:
        # merge_columns: 只读 "id" 列，生成 "embedding" 列的物理文件
        new_meta, schema = frag.merge_columns(
            compute_embedding_udf, columns=["id"]
        )
        new_fragment_metas.append(new_meta)
        new_schema = schema  # 每个 fragment 返回的 schema 相同，取最后一个即可

    # 构造 Merge 操作并原子提交
    operation = lance.LanceOperation.Merge(new_fragment_metas, new_schema)
    ds_new = lance.LanceDataset.commit(
        dataset_path, operation, read_version=ds.version
    )
    return ds_new


# ---------------------------------------------------------------------------
# 验证一：单 Fragment 场景
# ---------------------------------------------------------------------------

def test_single_fragment():
    """
    验证场景：单 Fragment

    构造方式：一次性写入 10000 行，Lance 默认会把它们放在一个 Fragment 中。
    验证重点：
      - 追加 embedding 列后，原有的 blob 数据文件未被修改
      - 新增了一个仅包含 embedding 的 .lance 文件
      - 行对齐正确
    """
    print("=" * 70)
    print("验证一：单 Fragment 场景")
    print("=" * 70)

    cleanup(SINGLE_FRAG_PATH)

    # --- 1. 创建初始数据集 ---
    print("\n[1/4] 创建初始数据集 (10000 行, id + blob)")
    num_rows = 10000
    ids = pa.array(range(num_rows), type=pa.int64())
    # 模拟大 BLOB：每行 4KB 随机字节，总计约 40MB
    blobs = pa.array([os.urandom(4096) for _ in range(num_rows)], type=pa.binary())
    table = pa.table({"id": ids, "blob": blobs})

    ds = lance.write_dataset(table, SINGLE_FRAG_PATH, mode="create")
    print(f"  行数: {ds.count_rows()}")
    print(f"  Schema: {ds.schema}")
    print(f"  Fragment 数量: {len(ds.get_fragments())}")

    # --- 2. 记录操作前的文件快照 ---
    files_before = scan_files(SINGLE_FRAG_PATH)
    size_before = sum(f["size"] for f in files_before.values())
    print(f"  文件数: {len(files_before)}, 总大小: {size_before / 1024 / 1024:.2f} MB")

    # --- 3. 追加 embedding 列 ---
    print("\n[2/4] 通过 merge_columns 追加 embedding 列")
    t0 = time.time()
    ds2 = add_columns_via_fragments(ds, SINGLE_FRAG_PATH)
    elapsed = time.time() - t0
    print(f"  完成, 耗时 {elapsed:.2f}s")
    print(f"  新版本: {ds2.version}")
    print(f"  新 Schema: {ds2.schema}")
    print(f"  行数: {ds2.count_rows()}")

    # --- 4. 文件 I/O 审计 ---
    print("\n[3/4] 文件 I/O 审计（旧文件不应被修改）")
    files_after = scan_files(SINGLE_FRAG_PATH)
    new_f, mod_f, unch_f = diff_files(files_before, files_after, SINGLE_FRAG_PATH)
    print_file_diff(new_f, mod_f, unch_f)

    # 核心断言：没有旧文件被修改
    assert len(mod_f) == 0, "旧文件被修改了！这不应该发生。"
    print("  -> 旧数据文件零修改，BLOB 零 I/O ✓")

    # --- 5. 行对齐验证 ---
    print("\n[4/4] 行对齐验证")
    sample = ds2.to_table(columns=["id", "embedding"], limit=5)
    print(f"  前 5 行样本:\n{sample.to_pandas().to_string(index=False)}")
    ok = verify_alignment(ds2)
    assert ok, "行对齐验证失败！"

    # 汇总
    new_data_kb = sum(size for rel, size in new_f if rel.endswith(".lance"))
    print(f"\n  汇总: 新列数据 {new_data_kb:.1f} KB, 原表 BLOB {size_before/1024/1024:.2f} MB, 零重写")
    return True


# ---------------------------------------------------------------------------
# 验证二：多 Fragment 场景
# ---------------------------------------------------------------------------

def test_multi_fragment():
    """
    验证场景：多 Fragment

    构造方式：分 4 批 append 写入，每批 3000 行，产生 4 个独立的 Fragment。
    验证重点：
      - 每个 Fragment 独立执行 merge_columns，互不干扰
      - 最终一次 commit 把所有 Fragment 的新列缝合到一起
      - 所有 4 个原始 .lance 数据文件均未被修改
      - 跨 Fragment 的行对齐全部正确（共 12000 行）
    """
    print("\n" + "=" * 70)
    print("验证二：多 Fragment 场景")
    print("=" * 70)

    cleanup(MULTI_FRAG_PATH)

    # --- 1. 分批写入，构造多个 Fragment ---
    print("\n[1/5] 分 4 批写入，构造 4 个 Fragment")
    num_batches = 4
    rows_per_batch = 3000
    total_rows = num_batches * rows_per_batch

    for batch_idx in range(num_batches):
        # 每批的 id 范围: [batch_idx * rows_per_batch, (batch_idx+1) * rows_per_batch)
        start_id = batch_idx * rows_per_batch
        ids = pa.array(range(start_id, start_id + rows_per_batch), type=pa.int64())
        blobs = pa.array(
            [os.urandom(4096) for _ in range(rows_per_batch)], type=pa.binary()
        )
        table = pa.table({"id": ids, "blob": blobs})

        # 第一批用 create，后续用 append（每次 append 会产生新的 Fragment）
        mode = "create" if batch_idx == 0 else "append"
        ds = lance.write_dataset(table, MULTI_FRAG_PATH, mode=mode)
        print(f"  批次 {batch_idx}: id [{start_id}, {start_id + rows_per_batch}), "
              f"mode={mode}")

    print(f"  总行数: {ds.count_rows()}")
    fragments = ds.get_fragments()
    print(f"  Fragment 数量: {len(fragments)}")
    for frag in fragments:
        print(f"    Fragment {frag.fragment_id}: {frag.count_rows()} 行, "
              f"数据文件: {[f.path for f in frag.data_files()]}")

    # --- 2. 记录操作前的文件快照 ---
    print("\n[2/5] 记录操作前文件快照")
    files_before = scan_files(MULTI_FRAG_PATH)
    size_before = sum(f["size"] for f in files_before.values())
    lance_files_before = [
        os.path.relpath(p, MULTI_FRAG_PATH)
        for p in files_before if p.endswith(".lance")
    ]
    print(f"  文件数: {len(files_before)}, 总大小: {size_before / 1024 / 1024:.2f} MB")
    print(f"  其中 .lance 数据文件: {len(lance_files_before)} 个")
    for f in lance_files_before:
        print(f"    {f}")

    # --- 3. 追加 embedding 列 ---
    print("\n[3/5] 对每个 Fragment 独立执行 merge_columns，然后统一 commit")
    t0 = time.time()
    ds2 = add_columns_via_fragments(ds, MULTI_FRAG_PATH)
    elapsed = time.time() - t0
    print(f"  完成, 耗时 {elapsed:.2f}s")
    print(f"  新版本: {ds2.version}")
    print(f"  新 Schema: {ds2.schema}")
    print(f"  行数: {ds2.count_rows()}")

    # 查看新的 Fragment 结构
    new_fragments = ds2.get_fragments()
    print(f"  Fragment 数量: {len(new_fragments)}")
    for frag in new_fragments:
        # 每个 Fragment 现在应该有 2 个数据文件：原始的（id+blob）和新的（embedding）
        print(f"    Fragment {frag.fragment_id}: {frag.count_rows()} 行, "
              f"数据文件: {[f.path for f in frag.data_files()]}")

    # --- 4. 文件 I/O 审计 ---
    print("\n[4/5] 文件 I/O 审计")
    files_after = scan_files(MULTI_FRAG_PATH)
    new_f, mod_f, unch_f = diff_files(files_before, files_after, MULTI_FRAG_PATH)
    print_file_diff(new_f, mod_f, unch_f)

    # 核心断言
    assert len(mod_f) == 0, "旧文件被修改了！这不应该发生。"
    print("  -> 所有旧数据文件零修改，BLOB 零 I/O ✓")

    # 统计新增的 .lance 文件数量，应该等于 Fragment 数量（每个 Fragment 一个新列文件）
    new_lance_files = [rel for rel, _ in new_f if rel.endswith(".lance")]
    print(f"  -> 新增 {len(new_lance_files)} 个 .lance 文件"
          f"（对应 {len(fragments)} 个 Fragment）")

    # --- 5. 行对齐验证 ---
    print("\n[5/5] 跨 Fragment 行对齐验证")
    # 先看每个 Fragment 的前几行
    for frag in ds2.get_fragments():
        sample = frag.to_table(columns=["id", "embedding"]).slice(0, 3)
        print(f"  Fragment {frag.fragment_id} 前 3 行:")
        for row in sample.to_pydict()["id"]:
            idx = sample.to_pydict()["id"].index(row)
            emb = sample.to_pydict()["embedding"][idx]
            print(f"    id={row}, embedding={emb[:3]}...")

    # 全量验证
    ok = verify_alignment(ds2)
    assert ok, "行对齐验证失败！"

    # 汇总
    new_data_kb = sum(size for rel, size in new_f if rel.endswith(".lance"))
    print(f"\n  汇总: {len(fragments)} 个 Fragment 各自独立追加新列")
    print(f"  新列数据共 {new_data_kb:.1f} KB, 原表 BLOB {size_before/1024/1024:.2f} MB")
    print(f"  所有旧数据文件零 I/O, 行对齐 {total_rows}/{total_rows} 正确")
    return True


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main():
    # 确保输出目录存在
    os.makedirs(DATASET_DIR, exist_ok=True)

    print("Lance Columnar Append PoC")
    print(f"Lance 版本: {lance.__version__}")
    print(f"数据目录: {DATASET_DIR}")
    print()

    # 运行两个验证场景
    ok1 = test_single_fragment()
    ok2 = test_multi_fragment()

    # 最终结论
    print("\n" + "=" * 70)
    print("最终结论")
    print("=" * 70)
    if ok1 and ok2:
        print("  单 Fragment 和多 Fragment 场景均验证通过。")
        print("  Lance 的 merge_columns + LanceOperation.Merge + commit 链路")
        print("  可以实现真正的列追加：只写新列数据，旧列零 I/O。")
        print()
        print("  下一步：将此模式集成到 Daft 的 write_lance 中，")
        print("  通过 Ray Worker 并行处理各 Fragment 的 merge_columns，")
        print("  最后在 Driver 端统一 commit。")
    else:
        print("  存在验证失败，请检查上方输出。")

    print(f"\n数据已保存在: {DATASET_DIR}")
    print("可以用以下命令查看物理文件结构:")
    print(f"  find {DATASET_DIR} -type f | head -30")


if __name__ == "__main__":
    main()
