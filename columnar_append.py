"""
Lance 列追加模块
===============

给已有的 Lance 表追加新列，不重写旧列数据（BLOB 零 I/O）。

基于 Daft write_lance(mode="merge") 封装，自动处理：
  - fragment_id 和 _rowaddr 的注入与清理
  - 只读取 transform 需要的列（避免读 BLOB）
  - 版本冲突时自动重试

用法示例::

    from columnar_append import add_columns

    # 给表加一个 score 列（只读 id 列，不读 blob）
    add_columns(
        "/path/to/table",
        lambda df: df.with_column("score", df["id"].cast(daft.DataType.float64()) * 0.1),
        read_columns=["id"],
    )
"""

import logging
from typing import Any, Callable

import daft

logger = logging.getLogger(__name__)

_META_COLS = {"fragment_id", "_rowaddr", "_rowid"}


def add_columns(
    uri: str,
    transform: Callable[[daft.DataFrame], daft.DataFrame],
    read_columns: list[str] | None = None,
    io_config: Any = None,
    max_retries: int = 3,
    _before_write_hook: Callable[[], None] | None = None,
    **kwargs: Any,
) -> dict:
    """
    给已有的 Lance 表追加新列，不重写旧列数据。

    参数：
      uri: Lance 数据集路径（本地或 S3）
      transform: 转换函数，接收 DataFrame（含原表列），返回带新列的 DataFrame。
                 函数内部不需要关心 fragment_id/_rowaddr，这些会自动处理。
      read_columns: 指定 transform 需要读取的原表列名。
                    如果为 None，会读取所有列。
                    建议显式指定，避免不必要的 I/O。
      io_config: Daft IOConfig，用于远程存储（S3 等）
      max_retries: 版本冲突时的最大重试次数
      _before_write_hook: 内部测试用钩子，在写入前执行（用于注入并发操作）
      **kwargs: 传递给 write_lance 的额外参数

    返回：
      dict: 包含 num_fragments, num_deleted_rows, num_small_files, version

    异常：
      ValueError: transform 没有产生任何新列
      RuntimeError: 版本冲突重试超过 max_retries 次
    """
    for attempt in range(max_retries + 1):
        try:
            result = _add_columns_once(
                uri, transform, read_columns, io_config,
                _before_write_hook=_before_write_hook if attempt == 0 else None,
                **kwargs,
            )
            if attempt > 0:
                logger.info("版本冲突重试成功 (attempt %d)", attempt)
            return result
        except Exception as e:
            error_msg = str(e)
            is_conflict = (
                "reduced fragment count" in error_msg
                or "conflict" in error_msg.lower()
            )
            if not is_conflict or attempt >= max_retries:
                raise
            logger.warning(
                "版本冲突 (attempt %d/%d): %s，准备重试...",
                attempt, max_retries, e,
            )

    raise RuntimeError("不应到达此处")


def _add_columns_once(
    uri: str,
    transform: Callable[[daft.DataFrame], daft.DataFrame],
    read_columns: list[str] | None,
    io_config: Any,
    _before_write_hook: Callable[[], None] | None = None,
    **kwargs: Any,
) -> dict:
    """单次执行列追加的内部实现。"""
    # 1. 读取，自动带上 fragment_id 和 _rowaddr
    read_kwargs: dict[str, Any] = {}
    if io_config is not None:
        read_kwargs["io_config"] = io_config

    df = daft.read_lance(
        uri,
        include_fragment_id=True,
        default_scan_options={"with_row_address": True},
        **read_kwargs,
    )

    # 2. 获取原表的列名（不含元数据列）
    original_cols = [c for c in df.column_names if c not in _META_COLS]

    # 3. 如果指定了 read_columns，只选这些列 + 元数据列
    if read_columns is not None:
        select_cols = list(_META_COLS & set(df.column_names)) + list(read_columns)
        seen: set[str] = set()
        unique_cols: list[str] = []
        for c in select_cols:
            if c not in seen:
                seen.add(c)
                unique_cols.append(c)
        df = df.select(*unique_cols)

    # 4. 调用用户的 transform
    df_transformed = transform(df)

    # 5. 确定新增的列
    new_cols = [
        c for c in df_transformed.column_names
        if c not in original_cols and c not in _META_COLS
    ]
    if len(new_cols) == 0:
        raise ValueError(
            "transform 没有产生任何新列。"
            "请确保 transform 返回的 DataFrame 包含新列。"
        )

    logger.debug("新增列: %s", new_cols)

    # 6. 测试钩子：在写入前执行
    if _before_write_hook is not None:
        _before_write_hook()

    # 7. 只保留 fragment_id + _rowaddr + 新列，用 mode="merge" 写回
    keep_cols = ["fragment_id", "_rowaddr"] + new_cols
    df_to_write = df_transformed.select(*keep_cols)

    result = df_to_write.write_lance(uri, mode="merge", io_config=io_config, **kwargs)
    result_dict = result.collect().to_pydict()

    return {k: v[0] for k, v in result_dict.items()}
