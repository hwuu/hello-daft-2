"""
端到端验证：Daft 现有 mode="merge" 的 BLOB 零 I/O 能力
=========================================================

验证目标：
  用 Daft 现有的 write_lance(mode="merge") 给一张含 BLOB 的表追加新列，
  检查是否真正实现了"旧列零 I/O"。

验证流程：
  1. 用 Lance 直接创建一张含 id + blob 的表（多 Fragment）
  2. 用 Daft 读取表（带 fragment_id + _rowaddr）
  3. 用 Daft 计算新列 embedding
  4. 用 write_lance(mode="merge") 写回
  5. 审计文件变更，验证旧 BLOB 文件是否被修改
  6. 验证行对齐正确性

对比：
  - 如果 mode="merge" 已经满足零 I/O 需求，后续只需加版本冲突重试
  - 如果不满足，需要改用 fragment.merge_columns() 替换 fragment.merge()
"""

import os
import shutil
import time

import pyarrow as pa
import lance
import daft

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lance_data")
MERGE_TEST_PATH = os.path.join(DATASET_DIR, "daft_merge_test")


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def cleanup(path):
    if os.path.exists(path):
        shutil.rmtree(path)


def scan_files(dataset_path):
    """扫描目录下所有文件，记录路径、大小、修改时间。"""
    result = {}
    for root, _dirs, filenames in os.walk(dataset_path):
        for fname in filenames:
            full_path = os.path.join(root, fname)
            stat = os.stat(full_path)
            result[full_path] = {"size": stat.st_size, "mtime": stat.st_mtime}
    return result


def diff_files(before, after, dataset_path):
    """对比文件快照，分类为新增/修改/未变化。"""
    new_files, modified_files, unchanged_files = [], [], []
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
    print(f"  新增文件: {len(new_files)}")
    for rel, size_kb in new_files:
        print(f"    + {rel}  ({size_kb:.1f} KB)")
    print(f"  被修改文件: {len(modified_files)}")
    for rel, size_kb in modified_files:
        print(f"    ~ {rel}  ({size_kb:.1f} KB)")
    print(f"  未变化文件: {len(unchanged_files)}")
    for rel, size_kb in unchanged_files:
        print(f"    = {rel}  ({size_kb:.1f} KB)")


# ---------------------------------------------------------------------------
# 主测试
# ---------------------------------------------------------------------------

def test_daft_merge_blob_zero_io():
    """
    端到端测试：Daft mode="merge" 是否对 BLOB 列实现零 I/O。

    步骤：
      1. 用 Lance 直接创建多 Fragment 数据集（id + blob）
      2. 用 Daft 读取，带上 fragment_id 和 _rowaddr
      3. 只选 id 列计算 embedding（不读 blob）
      4. 用 write_lance(mode="merge") 写回
      5. 检查旧文件是否被修改
    """
    print("=" * 70)
    print("端到端验证：Daft mode='merge' BLOB 零 I/O")
    print("=" * 70)

    cleanup(MERGE_TEST_PATH)
    os.makedirs(DATASET_DIR, exist_ok=True)

    # --- 1. 创建多 Fragment 数据集 ---
    print("\n[1/6] 创建多 Fragment 数据集 (4 批, 每批 3000 行, 含 4KB BLOB)")
    num_batches = 4
    rows_per_batch = 3000

    for batch_idx in range(num_batches):
        start_id = batch_idx * rows_per_batch
        ids = pa.array(range(start_id, start_id + rows_per_batch), type=pa.int64())
        blobs = pa.array(
            [os.urandom(4096) for _ in range(rows_per_batch)], type=pa.binary()
        )
        table = pa.table({"id": ids, "blob": blobs})
        mode = "create" if batch_idx == 0 else "append"
        ds = lance.write_dataset(table, MERGE_TEST_PATH, mode=mode)
        print(f"  批次 {batch_idx}: id [{start_id}, {start_id + rows_per_batch}), mode={mode}")

    total_rows = ds.count_rows()
    num_fragments = len(ds.get_fragments())
    print(f"  总行数: {total_rows}, Fragment 数: {num_fragments}")

    # --- 2. 记录操作前文件快照 ---
    print("\n[2/6] 记录操作前文件快照")
    files_before = scan_files(MERGE_TEST_PATH)
    size_before = sum(f["size"] for f in files_before.values())
    lance_files_before = {
        p: info for p, info in files_before.items() if p.endswith(".lance")
    }
    print(f"  文件数: {len(files_before)}, 总大小: {size_before / 1024 / 1024:.2f} MB")
    print(f"  其中 .lance 数据文件: {len(lance_files_before)} 个")

    # --- 3. 用 Daft 读取（带 fragment_id + _rowaddr） ---
    print("\n[3/6] 用 Daft 读取表（带 fragment_id + _rowaddr）")
    df = daft.read_lance(
        MERGE_TEST_PATH,
        include_fragment_id=True,
        default_scan_options={"with_row_address": True},
    )
    print(f"  列: {df.column_names}")

    # --- 4. 计算新列（只用 id，不读 blob） ---
    print("\n[4/6] 计算 embedding 列（只依赖 id 列，不读 blob）")
    # 只选需要的列：fragment_id, _rowaddr, id（用于计算）
    # 不选 blob 列，避免不必要的 I/O
    df_slim = df.select("fragment_id", "_rowaddr", "id")

    # 用 Daft expression 计算 embedding（简单的确定性计算）
    # 注意：mode="merge" 需要 fragment_id 和 _rowaddr 列
    # 这里用一个简单的 float 列代替 embedding，验证机制是否工作
    df_with_emb = df_slim.with_column(
        "score",
        (df_slim["id"].cast(daft.DataType.float64()) * 0.1),
    )
    print(f"  输出列: {df_with_emb.column_names}")

    # --- 5. 用 mode="merge" 写回 ---
    print("\n[5/6] 用 write_lance(mode='merge') 写回")
    t0 = time.time()
    result = df_with_emb.write_lance(MERGE_TEST_PATH, mode="merge")
    elapsed = time.time() - t0
    print(f"  完成, 耗时 {elapsed:.2f}s")
    result_dict = result.collect().to_pydict()
    print(f"  结果: {result_dict}")

    # --- 6. 文件 I/O 审计 ---
    print("\n[6/6] 文件 I/O 审计")
    files_after = scan_files(MERGE_TEST_PATH)
    new_f, mod_f, unch_f = diff_files(files_before, files_after, MERGE_TEST_PATH)
    print_file_diff(new_f, mod_f, unch_f)

    # 核心检查：旧的 .lance 数据文件是否被修改
    modified_lance = [rel for rel, _ in mod_f if rel.endswith(".lance")]
    if len(modified_lance) == 0:
        print("\n  -> 旧 .lance 数据文件零修改，BLOB 零 I/O ✓")
    else:
        print(f"\n  -> 警告: {len(modified_lance)} 个旧 .lance 文件被修改!")
        for f in modified_lance:
            print(f"    ~ {f}")

    # --- 7. 验证数据正确性 ---
    print("\n验证数据正确性:")
    ds2 = lance.dataset(MERGE_TEST_PATH)
    print(f"  新版本: {ds2.version}")
    print(f"  新 Schema: {ds2.schema}")
    print(f"  行数: {ds2.count_rows()}")

    # 检查 score 列是否存在且对齐
    sample = ds2.to_table(columns=["id", "score"], limit=10)
    print(f"  前 10 行样本:")
    print(f"  {sample.to_pandas().to_string(index=False)}")

    # 全量验证
    full = ds2.to_table(columns=["id", "score"])
    ids = full.column("id").to_pylist()
    scores = full.column("score").to_pylist()
    mismatches = 0
    for i in range(len(ids)):
        expected = float(ids[i]) * 0.1
        if scores[i] is None or abs(scores[i] - expected) > 1e-2:
            mismatches += 1
            if mismatches <= 3:
                print(f"    MISMATCH row {i}: id={ids[i]}, expected={expected}, got={scores[i]}")

    if mismatches == 0:
        print(f"  全部 {len(ids)} 行对齐正确!")
    else:
        print(f"  发现 {mismatches}/{len(ids)} 行不匹配!")

    # 汇总
    new_data_kb = sum(size for rel, size in new_f if rel.endswith(".lance"))
    print(f"\n{'=' * 70}")
    print("汇总")
    print(f"{'=' * 70}")
    print(f"  原表 BLOB 数据: {size_before / 1024 / 1024:.2f} MB")
    print(f"  新列数据写入: {new_data_kb:.1f} KB")
    print(f"  旧 .lance 文件被修改: {len(modified_lance)} 个")
    print(f"  行对齐: {len(ids) - mismatches}/{len(ids)} 正确")

    if len(modified_lance) == 0 and mismatches == 0:
        print("\n  结论: Daft 现有的 mode='merge' 已经实现了 BLOB 零 I/O!")
        print("  后续工作:")
        print("    1. 加版本冲突重试逻辑")
        print("    2. 优化用户体验（自动注入 fragment_id/_rowaddr）")
        print("    3. 性能基准测试")
    else:
        print("\n  结论: mode='merge' 存在问题，需要进一步调查。")

    return len(modified_lance) == 0 and mismatches == 0


if __name__ == "__main__":
    print(f"Daft 版本: {daft.__version__}")
    print(f"Lance 版本: {lance.__version__}")
    print()
    test_daft_merge_blob_zero_io()
