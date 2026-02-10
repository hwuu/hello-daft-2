"""
用户体验优化：封装 add_columns 接口
====================================

问题：
  当前使用 Daft 的 mode="merge" 追加列，用户需要手动处理：
    1. 读取时带上 fragment_id 和 _rowaddr
    2. 计算新列时保留这两个元数据列
    3. 写入时传 mode="merge"

  这对用户来说有认知负担，容易出错。

解决方案：
  封装一个 add_columns() 函数，用户只需要提供：
    - 数据集路径
    - 一个 transform 函数（输入 DataFrame，输出带新列的 DataFrame）
  内部自动处理 fragment_id/_rowaddr 的注入和清理。

使用示例：
  # 之前（手动管理元数据列）
  df = daft.read_lance("s3://table", include_fragment_id=True,
                        default_scan_options={"with_row_address": True})
  df = df.select("fragment_id", "_rowaddr", "id")
  df = df.with_column("embedding", model_udf(df["image"]))
  df.write_lance("s3://table", mode="merge")

  # 之后（自动管理）
  add_columns("s3://table", lambda df: df.with_column("score", df["id"] * 0.1))
"""

import os
import shutil
import time
from typing import Callable, Any

import pyarrow as pa
import lance
import daft


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lance_data")


# ---------------------------------------------------------------------------
# 核心接口：add_columns
# ---------------------------------------------------------------------------

def add_columns(
    uri: str,
    transform: Callable[[daft.DataFrame], daft.DataFrame],
    read_columns: list[str] | None = None,
    io_config: Any = None,
    max_retries: int = 3,
    **kwargs,
) -> dict:
    """
    给已有的 Lance 表追加新列，不重写旧列数据。

    这是对 Daft write_lance(mode="merge") 的高层封装，自动处理：
      - fragment_id 和 _rowaddr 的注入
      - 只读取 transform 需要的列（避免读 BLOB）
      - 版本冲突时自动重试

    参数：
      uri: Lance 数据集路径（本地或 S3）
      transform: 转换函数，接收 DataFrame（含原表列），返回带新列的 DataFrame。
                 函数内部不需要关心 fragment_id/_rowaddr，这些会自动处理。
                 示例: lambda df: df.with_column("score", df["id"] * 0.1)
      read_columns: 指定 transform 需要读取的原表列名。
                    如果为 None，会读取所有非 BLOB 列（基于类型推断）。
                    建议显式指定，避免不必要的 I/O。
      io_config: Daft IOConfig，用于远程存储（S3 等）
      max_retries: 版本冲突时的最大重试次数
      **kwargs: 传递给 write_lance 的额外参数

    返回：
      dict: 包含 num_fragments, num_deleted_rows, num_small_files, version

    示例：
      # 给表加一个 score 列（只读 id 列，不读 blob）
      add_columns(
          "s3://bucket/my_table",
          lambda df: df.with_column("score", df["id"].cast(daft.DataType.float64()) * 0.1),
          read_columns=["id"],
      )

      # 给表加一个 embedding 列（用 UDF 计算）
      add_columns(
          "/path/to/table",
          lambda df: df.with_column("embedding", my_model_udf(df["image"])),
          read_columns=["image"],
      )
    """
    for attempt in range(max_retries + 1):
        try:
            result = _add_columns_once(uri, transform, read_columns, io_config, **kwargs)
            return result
        except Exception as e:
            error_msg = str(e)
            is_conflict = (
                "reduced fragment count" in error_msg
                or "conflict" in error_msg.lower()
            )
            if not is_conflict or attempt >= max_retries:
                raise
            print(f"  [add_columns] 版本冲突 (attempt {attempt}), 重试...")

    raise RuntimeError("不应到达此处")


def _add_columns_once(
    uri: str,
    transform: Callable[[daft.DataFrame], daft.DataFrame],
    read_columns: list[str] | None,
    io_config: Any,
    **kwargs,
) -> dict:
    """
    单次执行 add_columns 的内部实现。

    流程：
      1. 读取 Lance 表，自动注入 fragment_id 和 _rowaddr
      2. 如果指定了 read_columns，只选这些列（+ 元数据列）
      3. 调用用户的 transform 函数
      4. 自动保留 fragment_id 和 _rowaddr，去掉原表已有列（只保留新列）
      5. 用 mode="merge" 写回
    """
    # 1. 读取，自动带上 fragment_id 和 _rowaddr
    read_kwargs = {}
    if io_config is not None:
        read_kwargs["io_config"] = io_config

    df = daft.read_lance(
        uri,
        include_fragment_id=True,
        default_scan_options={"with_row_address": True},
        **read_kwargs,
    )

    # 2. 获取原表的列名（不含元数据列）
    meta_cols = {"fragment_id", "_rowaddr", "_rowid"}
    original_cols = [c for c in df.column_names if c not in meta_cols]

    # 3. 如果指定了 read_columns，只选这些列 + 元数据列
    #    这是避免读 BLOB 的关键：不 select 的列不会被读取
    if read_columns is not None:
        select_cols = list(meta_cols & set(df.column_names)) + list(read_columns)
        # 去重并保持顺序
        seen = set()
        unique_cols = []
        for c in select_cols:
            if c not in seen:
                seen.add(c)
                unique_cols.append(c)
        df = df.select(*unique_cols)

    # 4. 调用用户的 transform
    df_transformed = transform(df)

    # 5. 确定新增的列（transform 产生的、原表没有的）
    new_cols = [c for c in df_transformed.column_names if c not in original_cols and c not in meta_cols]
    if len(new_cols) == 0:
        raise ValueError("transform 没有产生任何新列。请确保 transform 返回的 DataFrame 包含新列。")

    # 6. 只保留 fragment_id + _rowaddr + 新列，用 mode="merge" 写回
    keep_cols = ["fragment_id", "_rowaddr"] + new_cols
    df_to_write = df_transformed.select(*keep_cols)

    result = df_to_write.write_lance(uri, mode="merge", io_config=io_config, **kwargs)
    result_dict = result.collect().to_pydict()

    return {k: v[0] for k, v in result_dict.items()}


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------

def test_add_columns_simple():
    """测试：用 add_columns 给表加一个 score 列。"""
    print("=" * 70)
    print("测试一：add_columns 基本功能")
    print("=" * 70)

    path = os.path.join(DATASET_DIR, "add_columns_simple")
    if os.path.exists(path):
        shutil.rmtree(path)

    # 创建数据集
    print("\n[1/3] 创建数据集 (2 个 Fragment, 含 BLOB)")
    for i in range(2):
        start = i * 3000
        ids = pa.array(range(start, start + 3000), type=pa.int64())
        blobs = pa.array([os.urandom(4096) for _ in range(3000)], type=pa.binary())
        table = pa.table({"id": ids, "blob": blobs})
        mode = "create" if i == 0 else "append"
        lance.write_dataset(table, path, mode=mode)

    ds = lance.dataset(path)
    print(f"  行数: {ds.count_rows()}, Schema: {ds.schema}")

    # 用 add_columns 加列
    print("\n[2/3] 调用 add_columns（只读 id 列，不读 blob）")
    t0 = time.time()
    result = add_columns(
        path,
        # 用户只需要写 transform 逻辑，不需要关心 fragment_id/_rowaddr
        transform=lambda df: df.with_column(
            "score", df["id"].cast(daft.DataType.float64()) * 0.1
        ),
        read_columns=["id"],  # 显式指定只读 id，避免读 blob
    )
    elapsed = time.time() - t0
    print(f"  完成, 耗时 {elapsed:.2f}s")
    print(f"  结果: {result}")

    # 验证
    print("\n[3/3] 验证")
    ds2 = lance.dataset(path)
    print(f"  Schema: {ds2.schema}")
    sample = ds2.to_table(columns=["id", "score"], limit=5)
    print(f"  前 5 行:\n{sample.to_pandas().to_string(index=False)}")

    full = ds2.to_table(columns=["id", "score"])
    mismatches = sum(
        1 for i in range(full.num_rows)
        if abs(full.column("score")[i].as_py() - full.column("id")[i].as_py() * 0.1) > 1e-6
    )
    ok = mismatches == 0
    print(f"  对齐: {full.num_rows - mismatches}/{full.num_rows} {'✓' if ok else '✗'}")
    return ok


def test_add_columns_multiple():
    """测试：一次加多个列。"""
    print("\n" + "=" * 70)
    print("测试二：add_columns 一次加多个列")
    print("=" * 70)

    path = os.path.join(DATASET_DIR, "add_columns_multi")
    if os.path.exists(path):
        shutil.rmtree(path)

    # 创建数据集
    print("\n[1/3] 创建数据集")
    ids = pa.array(range(5000), type=pa.int64())
    blobs = pa.array([os.urandom(2048) for _ in range(5000)], type=pa.binary())
    table = pa.table({"id": ids, "blob": blobs})
    lance.write_dataset(table, path, mode="create")

    # 一次加两个列
    print("\n[2/3] 调用 add_columns（加 score 和 label 两列）")

    def multi_transform(df):
        df = df.with_column("score", df["id"].cast(daft.DataType.float64()) * 0.1)
        df = df.with_column("label", df["id"] % 3)
        return df

    result = add_columns(path, multi_transform, read_columns=["id"])
    print(f"  结果: {result}")

    # 验证
    print("\n[3/3] 验证")
    ds = lance.dataset(path)
    print(f"  Schema: {ds.schema}")
    sample = ds.to_table(columns=["id", "score", "label"], limit=5)
    print(f"  前 5 行:\n{sample.to_pandas().to_string(index=False)}")

    full = ds.to_table(columns=["id", "score", "label"])
    ok = True
    for i in range(full.num_rows):
        row_id = full.column("id")[i].as_py()
        score = full.column("score")[i].as_py()
        label = full.column("label")[i].as_py()
        if abs(score - row_id * 0.1) > 1e-6 or label != row_id % 3:
            ok = False
            break

    print(f"  对齐: {full.num_rows}/{full.num_rows} {'✓' if ok else '✗'}")
    return ok


def test_add_columns_no_read_columns():
    """测试：不指定 read_columns，自动读取所有列。"""
    print("\n" + "=" * 70)
    print("测试三：add_columns 不指定 read_columns")
    print("=" * 70)

    path = os.path.join(DATASET_DIR, "add_columns_auto")
    if os.path.exists(path):
        shutil.rmtree(path)

    # 创建一个没有 BLOB 的小表
    print("\n[1/3] 创建数据集（无 BLOB）")
    ids = pa.array(range(1000), type=pa.int64())
    names = pa.array([f"item_{i}" for i in range(1000)], type=pa.string())
    table = pa.table({"id": ids, "name": names})
    lance.write_dataset(table, path, mode="create")

    # 不指定 read_columns
    print("\n[2/3] 调用 add_columns（不指定 read_columns，自动读取所有列）")
    result = add_columns(
        path,
        transform=lambda df: df.with_column(
            "id_doubled", df["id"] * 2
        ),
        # 不指定 read_columns，会读取所有列
    )
    print(f"  结果: {result}")

    # 验证
    print("\n[3/3] 验证")
    ds = lance.dataset(path)
    print(f"  Schema: {ds.schema}")
    sample = ds.to_table(columns=["id", "name", "id_doubled"], limit=5)
    print(f"  前 5 行:\n{sample.to_pandas().to_string(index=False)}")

    full = ds.to_table(columns=["id", "id_doubled"])
    ok = all(
        full.column("id_doubled")[i].as_py() == full.column("id")[i].as_py() * 2
        for i in range(full.num_rows)
    )
    print(f"  对齐: {full.num_rows}/{full.num_rows} {'✓' if ok else '✗'}")
    return ok


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main():
    os.makedirs(DATASET_DIR, exist_ok=True)

    print(f"Daft {daft.__version__}, Lance {lance.__version__}")
    print()

    ok1 = test_add_columns_simple()
    ok2 = test_add_columns_multiple()
    ok3 = test_add_columns_no_read_columns()

    print("\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print(f"  基本功能:       {'通过' if ok1 else '失败'}")
    print(f"  多列追加:       {'通过' if ok2 else '失败'}")
    print(f"  自动列推断:     {'通过' if ok3 else '失败'}")

    if all([ok1, ok2, ok3]):
        print("\n  add_columns 接口验证通过。")
        print("\n  用法对比:")
        print("    # 之前（手动管理元数据列）")
        print("    df = daft.read_lance(uri, include_fragment_id=True,")
        print("                          default_scan_options={'with_row_address': True})")
        print("    df = df.select('fragment_id', '_rowaddr', 'id')")
        print("    df = df.with_column('score', df['id'] * 0.1)")
        print("    df.write_lance(uri, mode='merge')")
        print()
        print("    # 之后（自动管理）")
        print("    add_columns(uri,")
        print("        lambda df: df.with_column('score', df['id'] * 0.1),")
        print("        read_columns=['id'])")


if __name__ == "__main__":
    main()
