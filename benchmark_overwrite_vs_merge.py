"""
性能基准测试：mode="overwrite" vs mode="merge"
================================================

验证目标（来自需求文档）：
  - I/O 效率：验证 merge 模式下主表 BLOB 字段实现"零读取"和"零写入"
  - 耗时对比：merge 模式的执行时间应与新字段大小成正比，而非与全表大小成正比

测试方法：
  1. 创建不同大小的数据集（固定 BLOB 大小，变化行数）
  2. 对每个数据集分别用 overwrite 和 merge 追加一个 score 列
  3. 记录耗时和 I/O 量
  4. 验证：
     - overwrite 耗时应随全表大小线性增长
     - merge 耗时应基本恒定（只与新列大小相关）

注意：
  overwrite 模式需要重写整张表，所以我们用"读取 -> 加列 -> 全量写回"模拟。
  merge 模式直接用 Daft 的 write_lance(mode="merge")。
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
BENCH_DIR = os.path.join(DATASET_DIR, "benchmark")

# 测试不同规模：行数递增，BLOB 大小固定 4KB/行
# 这样全表大小大致为 rows * 4KB
TEST_SIZES = [3000, 6000, 12000, 24000]
BLOB_SIZE = 4096  # 每行 4KB


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def cleanup(path):
    if os.path.exists(path):
        shutil.rmtree(path)


def create_dataset(path, num_rows, num_fragments=4):
    """创建含 id + blob 的多 Fragment 数据集。"""
    cleanup(path)
    rows_per_frag = num_rows // num_fragments
    for i in range(num_fragments):
        start = i * rows_per_frag
        end = start + rows_per_frag
        ids = pa.array(range(start, end), type=pa.int64())
        blobs = pa.array([os.urandom(BLOB_SIZE) for _ in range(rows_per_frag)], type=pa.binary())
        table = pa.table({"id": ids, "blob": blobs})
        mode = "create" if i == 0 else "append"
        lance.write_dataset(table, path, mode=mode)


def get_dataset_size_mb(path):
    """计算数据集目录的总大小（MB）。"""
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / 1024 / 1024


def bench_overwrite(path, num_rows):
    """
    模拟 overwrite 模式追加新列：
      1. 读取整张表（包括 BLOB）
      2. 计算新列
      3. 全量重写

    这是目前没有 merge 模式时的做法，代价是读写全部 BLOB 数据。
    """
    # 读取全表
    ds = lance.dataset(path)
    table = ds.to_table()

    # 计算新列
    ids = table.column("id").to_pylist()
    scores = pa.array([float(i) * 0.1 for i in ids], type=pa.float64())
    new_table = table.append_column("score", scores)

    # 全量重写
    t0 = time.time()
    lance.write_dataset(new_table, path, mode="overwrite")
    elapsed = time.time() - t0
    return elapsed


def bench_merge(path, num_rows):
    """
    用 Daft 的 mode="merge" 追加新列：
      1. 读取表（只选 id + fragment_id + _rowaddr，不读 blob）
      2. 计算新列
      3. 用 merge 模式写回（只写新列文件）
    """
    # 读取（不读 blob）
    df = daft.read_lance(
        path,
        include_fragment_id=True,
        default_scan_options={"with_row_address": True},
    )
    df_slim = df.select("fragment_id", "_rowaddr", "id")

    # 计算新列
    df_with_score = df_slim.with_column(
        "score",
        df_slim["id"].cast(daft.DataType.float64()) * 0.1,
    )

    # merge 写回
    t0 = time.time()
    df_with_score.write_lance(path, mode="merge")
    elapsed = time.time() - t0
    return elapsed


# ---------------------------------------------------------------------------
# 主测试
# ---------------------------------------------------------------------------

def main():
    os.makedirs(BENCH_DIR, exist_ok=True)

    print("性能基准测试：overwrite vs merge")
    print(f"Daft {daft.__version__}, Lance {lance.__version__}")
    print(f"BLOB 大小: {BLOB_SIZE} bytes/行")
    print(f"测试规模: {TEST_SIZES} 行")
    print()

    results = []

    for num_rows in TEST_SIZES:
        print(f"{'=' * 60}")
        print(f"测试规模: {num_rows} 行")
        print(f"{'=' * 60}")

        # --- overwrite 基准 ---
        overwrite_path = os.path.join(BENCH_DIR, f"overwrite_{num_rows}")
        create_dataset(overwrite_path, num_rows)
        ds_size = get_dataset_size_mb(overwrite_path)
        print(f"  数据集大小: {ds_size:.2f} MB")

        overwrite_time = bench_overwrite(overwrite_path, num_rows)
        print(f"  overwrite 耗时: {overwrite_time:.3f}s")

        # --- merge 基准 ---
        # 重新创建干净的数据集（overwrite 已经改了 schema）
        merge_path = os.path.join(BENCH_DIR, f"merge_{num_rows}")
        create_dataset(merge_path, num_rows)

        merge_time = bench_merge(merge_path, num_rows)
        print(f"  merge 耗时:     {merge_time:.3f}s")

        speedup = overwrite_time / merge_time if merge_time > 0 else float("inf")
        print(f"  加速比:         {speedup:.1f}x")

        results.append({
            "rows": num_rows,
            "dataset_mb": ds_size,
            "overwrite_s": overwrite_time,
            "merge_s": merge_time,
            "speedup": speedup,
        })
        print()

    # --- 汇总表格 ---
    print("=" * 70)
    print("汇总")
    print("=" * 70)
    print(f"{'行数':>8} | {'数据集大小':>10} | {'overwrite':>10} | {'merge':>10} | {'加速比':>8}")
    print(f"{'-'*8:>8} | {'-'*10:>10} | {'-'*10:>10} | {'-'*10:>10} | {'-'*8:>8}")
    for r in results:
        print(f"{r['rows']:>8} | {r['dataset_mb']:>8.2f} MB | {r['overwrite_s']:>8.3f} s | {r['merge_s']:>8.3f} s | {r['speedup']:>6.1f} x")

    # --- 分析 ---
    print()
    print("分析:")

    # overwrite 耗时是否随数据集大小线性增长？
    if len(results) >= 2:
        ow_ratio = results[-1]["overwrite_s"] / results[0]["overwrite_s"]
        size_ratio = results[-1]["dataset_mb"] / results[0]["dataset_mb"]
        print(f"  数据集从 {results[0]['dataset_mb']:.1f} MB 增长到 {results[-1]['dataset_mb']:.1f} MB ({size_ratio:.1f}x)")
        print(f"  overwrite 耗时从 {results[0]['overwrite_s']:.3f}s 增长到 {results[-1]['overwrite_s']:.3f}s ({ow_ratio:.1f}x)")

        mg_ratio = results[-1]["merge_s"] / results[0]["merge_s"]
        print(f"  merge 耗时从 {results[0]['merge_s']:.3f}s 增长到 {results[-1]['merge_s']:.3f}s ({mg_ratio:.1f}x)")

        if mg_ratio < ow_ratio * 0.5:
            print("  -> merge 耗时增长远慢于 overwrite，符合预期")
        else:
            print("  -> merge 耗时增长与 overwrite 接近，需要进一步分析")

    # 清理
    print(f"\n基准测试数据保存在: {BENCH_DIR}")


if __name__ == "__main__":
    main()
