"""
版本冲突重试逻辑验证
====================

问题背景：
  在 poc_advanced_tests.py 验证五中发现，如果在执行 add_columns（merge）期间，
  另一个进程对主表做了 append 操作（新增了 Fragment），commit 会失败：
    "Merge operation reduced fragment count from 5 to 4"

  原因：我们的 Merge 操作只包含原来 4 个 Fragment 的新列元数据，
  但 append 新增了第 5 个 Fragment，Lance 认为我们在"减少" Fragment。

解决方案：
  实现一个重试机制：
    1. 尝试 commit
    2. 如果因版本冲突失败，读取最新版本的 Fragment 列表
    3. 找出新增的 Fragment（在我们 merge 期间被 append 的）
    4. 对新增的 Fragment 补做 merge_columns
    5. 用完整的 Fragment 列表重新 commit
    6. 重复直到成功或达到最大重试次数

  这个策略的关键优势：只对新增的 Fragment 补做计算，不重做已完成的工作。

验证内容：
  1. 模拟 merge 期间发生 append 的场景
  2. 验证重试逻辑能自动解决冲突
  3. 验证最终数据的完整性和正确性
"""

import os
import shutil
import time

import pyarrow as pa
import lance

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lance_data")
CONFLICT_RETRY_PATH = os.path.join(DATASET_DIR, "conflict_retry_test")


# ---------------------------------------------------------------------------
# 核心：带版本冲突重试的列追加函数
# ---------------------------------------------------------------------------

def add_columns_with_retry(
    dataset_path,
    udf,
    columns,
    max_retries=3,
    storage_options=None,
    _before_commit_hook=None,  # 测试用：在第一次 commit 前执行，用于注入并发操作
):
    """
    带版本冲突重试的列追加。

    这是整个重试逻辑的核心实现。流程如下：

    第一轮（正常流程）：
      1. 打开数据集，记录当前版本 V 和所有 Fragment
      2. 对每个 Fragment 执行 merge_columns(udf)，生成新列文件
      3. 尝试用 read_version=V 来 commit

    如果 commit 失败（版本冲突）：
      4. 重新打开数据集，获取最新版本 V' 和最新的 Fragment 列表
      5. 找出新增的 Fragment（V' 中有但 V 中没有的）
      6. 只对新增的 Fragment 执行 merge_columns（不重做已完成的）
      7. 合并所有 Fragment 的元数据，用 read_version=V' 重新 commit
      8. 如果再次失败，重复步骤 4-7

    参数：
      dataset_path: Lance 数据集路径
      udf: 计算新列的函数，签名 (RecordBatch) -> RecordBatch
      columns: UDF 需要读取的列名列表
      max_retries: 最大重试次数
      storage_options: 存储选项（S3 等）

    返回：
      更新后的 LanceDataset 对象
    """
    ds = lance.dataset(dataset_path, storage_options=storage_options)
    base_version = ds.version

    # 第一轮：对所有 Fragment 执行 merge_columns
    print(f"  [重试逻辑] 基于版本 {base_version} 开始 merge_columns")
    fragments = ds.get_fragments()
    fragment_results = {}  # fragment_id -> (new_meta, schema)
    new_schema = None

    for frag in fragments:
        new_meta, schema = frag.merge_columns(udf, columns=columns)
        fragment_results[frag.fragment_id] = (new_meta, schema)
        new_schema = schema
        print(f"    Fragment {frag.fragment_id}: merge_columns 完成")

    # 尝试 commit，如果失败则重试
    for attempt in range(max_retries + 1):
        # 测试钩子：在第一次 commit 前注入并发操作（如 append）
        if attempt == 0 and _before_commit_hook is not None:
            print(f"  [重试逻辑] 执行 before_commit_hook（模拟并发操作）")
            _before_commit_hook()

        # 收集所有已处理 Fragment 的元数据
        all_metas = [meta for meta, _ in fragment_results.values()]

        operation = lance.LanceOperation.Merge(all_metas, new_schema)

        try:
            read_version = base_version if attempt == 0 else ds.version
            print(f"  [重试逻辑] 尝试 commit (attempt {attempt}, read_version={read_version})")

            ds_new = lance.LanceDataset.commit(
                dataset_path,
                operation,
                read_version=read_version,
                storage_options=storage_options,
            )
            print(f"  [重试逻辑] commit 成功! 新版本: {ds_new.version}")
            return ds_new

        except OSError as e:
            error_msg = str(e)
            if "reduced fragment count" not in error_msg and "conflict" not in error_msg.lower():
                # 不是版本冲突错误，直接抛出
                raise

            if attempt >= max_retries:
                raise RuntimeError(
                    f"版本冲突重试 {max_retries} 次后仍然失败: {e}"
                ) from e

            # 版本冲突：找出新增的 Fragment，补做 merge_columns
            print(f"  [重试逻辑] 版本冲突 (attempt {attempt}): {e}")
            print(f"  [重试逻辑] 重新读取最新版本...")

            ds = lance.dataset(dataset_path, storage_options=storage_options)
            latest_fragments = ds.get_fragments()
            latest_frag_ids = {f.fragment_id for f in latest_fragments}
            known_frag_ids = set(fragment_results.keys())

            # 找出新增的 Fragment
            new_frag_ids = latest_frag_ids - known_frag_ids
            print(f"  [重试逻辑] 最新版本 {ds.version}, "
                  f"Fragment 数: {len(latest_fragments)}, "
                  f"新增: {len(new_frag_ids)} 个")

            if len(new_frag_ids) == 0:
                # 没有新增 Fragment，可能是其他类型的冲突
                raise RuntimeError(
                    f"版本冲突但没有新增 Fragment，无法自动解决: {e}"
                ) from e

            # 只对新增的 Fragment 执行 merge_columns
            for frag in latest_fragments:
                if frag.fragment_id in new_frag_ids:
                    print(f"    补做 Fragment {frag.fragment_id}: merge_columns")
                    new_meta, schema = frag.merge_columns(udf, columns=columns)
                    fragment_results[frag.fragment_id] = (new_meta, schema)
                    new_schema = schema

            # 下一轮循环会重新尝试 commit

    # 不应该到达这里
    raise RuntimeError("重试逻辑异常退出")


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------

def compute_embedding_udf(batch: pa.RecordBatch) -> pa.RecordBatch:
    """模拟 Embedding 计算。"""
    ids = batch.column("id").to_pylist()
    embeddings = pa.array(
        [[float(i) * 0.1] * 8 for i in ids],
        type=pa.list_(pa.float32(), 8),
    )
    return pa.record_batch([embeddings], ["embedding"])


def test_conflict_retry():
    """
    测试场景：
      1. 创建 4 个 Fragment 的数据集
      2. 对所有 Fragment 执行 merge_columns（但不 commit）
      3. 模拟另一个进程 append 新行（产生第 5 个 Fragment）
      4. 调用 add_columns_with_retry，验证它能自动解决冲突
    """
    print("=" * 70)
    print("验证：版本冲突重试逻辑")
    print("=" * 70)

    cleanup_path = CONFLICT_RETRY_PATH
    if os.path.exists(cleanup_path):
        shutil.rmtree(cleanup_path)

    # --- 1. 创建数据集 ---
    print("\n[1/4] 创建数据集 (4 个 Fragment, 每个 3000 行)")
    for i in range(4):
        start = i * 3000
        ids = pa.array(range(start, start + 3000), type=pa.int64())
        blobs = pa.array([os.urandom(1024) for _ in range(3000)], type=pa.binary())
        table = pa.table({"id": ids, "blob": blobs})
        mode = "create" if i == 0 else "append"
        lance.write_dataset(table, CONFLICT_RETRY_PATH, mode=mode)

    ds = lance.dataset(CONFLICT_RETRY_PATH)
    print(f"  版本: {ds.version}, 行数: {ds.count_rows()}, Fragment 数: {len(ds.get_fragments())}")

    # --- 2. 定义并发钩子：在 merge_columns 完成后、commit 前 append 新行 ---
    print("\n[2/4] 准备并发钩子（将在 merge_columns 完成后、commit 前触发）")

    def concurrent_append():
        """模拟另一个进程在 merge 期间 append 新行。"""
        new_ids = pa.array(range(12000, 13000), type=pa.int64())
        new_blobs = pa.array([os.urandom(1024) for _ in range(1000)], type=pa.binary())
        new_table = pa.table({"id": new_ids, "blob": new_blobs})
        lance.write_dataset(new_table, CONFLICT_RETRY_PATH, mode="append")
        ds_after = lance.dataset(CONFLICT_RETRY_PATH)
        print(f"    [钩子] append 完成: 版本 {ds_after.version}, "
              f"行数 {ds_after.count_rows()}, Fragment 数 {len(ds_after.get_fragments())}")

    # --- 3. 调用 add_columns_with_retry，钩子会在第一次 commit 前触发 ---
    print("\n[3/4] 调用 add_columns_with_retry（钩子将制造版本冲突）")

    t0 = time.time()
    ds_final = add_columns_with_retry(
        CONFLICT_RETRY_PATH,
        compute_embedding_udf,
        columns=["id"],
        max_retries=3,
        _before_commit_hook=concurrent_append,
    )
    elapsed = time.time() - t0
    print(f"  总耗时: {elapsed:.3f}s")

    # --- 4. 验证最终结果 ---
    print(f"\n[4/4] 验证最终结果")
    print(f"  最终版本: {ds_final.version}")
    print(f"  行数: {ds_final.count_rows()}")
    print(f"  Schema: {ds_final.schema}")
    print(f"  Fragment 数: {len(ds_final.get_fragments())}")

    # 检查所有行是否都有 embedding
    full = ds_final.to_table(columns=["id", "embedding"])
    ids = full.column("id").to_pylist()
    embeddings = full.column("embedding").to_pylist()

    null_count = sum(1 for e in embeddings if e is None)
    print(f"  embedding 为 null 的行: {null_count}")

    # 验证对齐
    mismatches = 0
    for i in range(len(ids)):
        if embeddings[i] is None:
            mismatches += 1
            continue
        expected = [float(ids[i]) * 0.1] * 8
        actual = embeddings[i]
        if any(abs(a - e) > 1e-2 for a, e in zip(actual, expected)):
            mismatches += 1

    if mismatches == 0:
        print(f"  全部 {len(ids)} 行（含新 append 的行）对齐正确!")
    else:
        print(f"  发现 {mismatches}/{len(ids)} 行不匹配")

    ok = mismatches == 0
    print(f"\n  结论: 版本冲突重试 {'通过' if ok else '失败'}")
    return ok


def test_no_conflict():
    """
    对照测试：没有版本冲突时，add_columns_with_retry 应该正常工作。
    """
    print("\n" + "=" * 70)
    print("对照验证：无冲突场景")
    print("=" * 70)

    path = os.path.join(DATASET_DIR, "no_conflict_test")
    if os.path.exists(path):
        shutil.rmtree(path)

    # 创建数据集
    print("\n[1/2] 创建数据集 (2 个 Fragment)")
    for i in range(2):
        start = i * 3000
        ids = pa.array(range(start, start + 3000), type=pa.int64())
        blobs = pa.array([os.urandom(1024) for _ in range(3000)], type=pa.binary())
        table = pa.table({"id": ids, "blob": blobs})
        mode = "create" if i == 0 else "append"
        lance.write_dataset(table, path, mode=mode)

    # 直接调用，不制造冲突
    print("\n[2/2] 调用 add_columns_with_retry（无冲突）")
    ds_final = add_columns_with_retry(path, compute_embedding_udf, columns=["id"])

    full = ds_final.to_table(columns=["id", "embedding"])
    mismatches = 0
    for i in range(full.num_rows):
        expected = [float(full.column("id")[i].as_py()) * 0.1] * 8
        actual = full.column("embedding")[i].as_py()
        if any(abs(a - e) > 1e-2 for a, e in zip(actual, expected)):
            mismatches += 1

    ok = mismatches == 0
    print(f"  行数: {ds_final.count_rows()}, 对齐: {full.num_rows - mismatches}/{full.num_rows}")
    print(f"  结论: 无冲突场景 {'通过' if ok else '失败'}")
    return ok


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main():
    os.makedirs(DATASET_DIR, exist_ok=True)

    print(f"Lance 版本: {lance.__version__}")
    print()

    ok1 = test_conflict_retry()
    ok2 = test_no_conflict()

    print("\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print(f"  版本冲突重试: {'通过' if ok1 else '失败'}")
    print(f"  无冲突对照:   {'通过' if ok2 else '失败'}")

    if ok1 and ok2:
        print("\n  add_columns_with_retry 逻辑验证通过。")
        print("  关键特性:")
        print("    - 自动检测 Merge+Append 版本冲突")
        print("    - 只对新增 Fragment 补做计算（增量重试，不重做已完成工作）")
        print("    - 可配置最大重试次数")
        print("    - 无冲突时零开销")


if __name__ == "__main__":
    main()
