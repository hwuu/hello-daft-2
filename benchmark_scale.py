"""
大规模本地性能测试
=================

对比 overwrite vs merge 在不同数据规模下的耗时和 I/O，
验证 merge 耗时是否与全表大小无关。

测试规模：10k / 20k / 40k / 80k / 160k 行，BLOB 8KB/行

用法::

    python benchmark_scale.py
"""

import os
import shutil
import time

import daft
import lance
import pyarrow as pa

from columnar_append import add_columns

BENCHMARK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lance_data", "benchmark_scale")

SCALES = [10_000, 20_000, 40_000, 80_000, 160_000]
BLOB_SIZE = 8 * 1024  # 8 KB
ROWS_PER_FRAGMENT = 10_000


def create_dataset(path: str, num_rows: int) -> None:
    """创建含 BLOB 的测试数据集，按 ROWS_PER_FRAGMENT 分 Fragment。"""
    written = 0
    frag_idx = 0
    while written < num_rows:
        batch_size = min(ROWS_PER_FRAGMENT, num_rows - written)
        ids = pa.array(range(written, written + batch_size), type=pa.int64())
        blobs = pa.array([os.urandom(BLOB_SIZE) for _ in range(batch_size)], type=pa.binary())
        table = pa.table({"id": ids, "blob": blobs})
        mode = "create" if frag_idx == 0 else "append"
        lance.write_dataset(table, path, mode=mode)
        written += batch_size
        frag_idx += 1


def bench_overwrite(path: str) -> float:
    """overwrite 方式追加列：读全表 → 加列 → 覆盖写回。"""
    t0 = time.perf_counter()
    ds = lance.dataset(path)
    table = ds.to_table(columns=["id", "blob"])
    scores = pa.array([row.as_py() * 0.1 for row in table.column("id")], type=pa.float64())
    new_table = table.append_column("score", scores)
    lance.write_dataset(new_table, path, mode="overwrite")
    return time.perf_counter() - t0


def bench_merge(path: str) -> float:
    """merge 方式追加列：只读 id，不读 blob。"""
    t0 = time.perf_counter()
    add_columns(
        path,
        transform=lambda df: df.with_column(
            "score", df["id"].cast(daft.DataType.float64()) * 0.1,
        ),
        read_columns=["id"],
    )
    return time.perf_counter() - t0


def format_size(num_rows: int) -> str:
    """格式化数据规模描述。"""
    blob_total = num_rows * BLOB_SIZE
    if blob_total >= 1024 ** 3:
        return f"{blob_total / 1024 ** 3:.1f} GB"
    return f"{blob_total / 1024 ** 2:.0f} MB"


def main():
    os.makedirs(BENCHMARK_DIR, exist_ok=True)

    print(f"Daft {daft.__version__}, Lance {lance.__version__}")
    print(f"BLOB 大小: {BLOB_SIZE // 1024} KB/行")
    print(f"每 Fragment: {ROWS_PER_FRAGMENT} 行")
    print()

    results = []

    for num_rows in SCALES:
        print(f"--- {num_rows:,} 行 ({format_size(num_rows)}) ---")

        # overwrite 测试
        path_ow = os.path.join(BENCHMARK_DIR, f"ow_{num_rows}")
        if os.path.exists(path_ow):
            shutil.rmtree(path_ow)
        print(f"  创建数据集 (overwrite)...")
        create_dataset(path_ow, num_rows)
        print(f"  运行 overwrite...")
        t_ow = bench_overwrite(path_ow)
        shutil.rmtree(path_ow)
        print(f"  overwrite: {t_ow:.2f}s")

        # merge 测试
        path_mg = os.path.join(BENCHMARK_DIR, f"mg_{num_rows}")
        if os.path.exists(path_mg):
            shutil.rmtree(path_mg)
        print(f"  创建数据集 (merge)...")
        create_dataset(path_mg, num_rows)
        print(f"  运行 merge...")
        t_mg = bench_merge(path_mg)
        shutil.rmtree(path_mg)
        print(f"  merge: {t_mg:.2f}s")

        speedup = t_ow / t_mg if t_mg > 0 else float("inf")
        results.append((num_rows, t_ow, t_mg, speedup))
        print(f"  加速比: {speedup:.1f}x")
        print()

    # 输出汇总表格
    print("=" * 72)
    print("性能对比汇总")
    print("=" * 72)
    print(f"{'规模':>12} | {'BLOB 总量':>10} | {'overwrite (s)':>14} | {'merge (s)':>10} | {'加速比':>6}")
    print("-" * 72)
    for num_rows, t_ow, t_mg, speedup in results:
        print(f"{num_rows:>12,} | {format_size(num_rows):>10} | {t_ow:>14.2f} | {t_mg:>10.2f} | {speedup:>5.1f}x")
    print("-" * 72)

    # 分析 merge 耗时与全表大小的相关性
    merge_times = [t_mg for _, _, t_mg, _ in results]
    ow_times = [t_ow for _, t_ow, _, _ in results]

    # overwrite 增长倍数（最大规模 / 最小规模）
    ow_growth = ow_times[-1] / ow_times[0] if ow_times[0] > 0 else float("inf")
    mg_growth = merge_times[-1] / merge_times[0] if merge_times[0] > 0 else float("inf")
    scale_growth = SCALES[-1] / SCALES[0]

    print()
    print("分析:")
    print(f"  数据规模增长: {scale_growth:.0f}x ({SCALES[0]:,} -> {SCALES[-1]:,})")
    print(f"  overwrite 耗时增长: {ow_growth:.1f}x")
    print(f"  merge 耗时增长: {mg_growth:.1f}x")
    print()

    if mg_growth < scale_growth * 0.5:
        print("  结论: merge 耗时增长远低于数据规模增长，")
        print("        验证了 merge 耗时与全表 BLOB 大小基本无关。")
    else:
        print("  结论: merge 耗时增长与数据规模增长接近，")
        print("        可能受新列数据量影响（新列大小与行数成正比）。")
        print("        但关键是 merge 不读写 BLOB，绝对耗时远低于 overwrite。")

    # 清理 benchmark 目录
    if os.path.exists(BENCHMARK_DIR):
        shutil.rmtree(BENCHMARK_DIR)
    print()
    print("临时数据已清理。")


if __name__ == "__main__":
    main()
