"""columnar_append 模块的单元测试。"""

import os
import pathlib

import daft
import lance
import pyarrow as pa
import pytest

from columnar_append import add_columns


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _create_dataset(path: str, num_fragments: int = 1, rows_per_fragment: int = 3000,
                    blob_size: int = 1024) -> lance.LanceDataset:
    """创建测试用 Lance 数据集。"""
    for i in range(num_fragments):
        start = i * rows_per_fragment
        ids = pa.array(range(start, start + rows_per_fragment), type=pa.int64())
        blobs = pa.array([os.urandom(blob_size) for _ in range(rows_per_fragment)],
                         type=pa.binary())
        table = pa.table({"id": ids, "blob": blobs})
        mode = "create" if i == 0 else "append"
        lance.write_dataset(table, path, mode=mode)
    return lance.dataset(path)


def _snapshot_mtimes(path: str) -> dict[str, float]:
    """记录目录下所有 .lance 文件的 mtime。"""
    result = {}
    for p in pathlib.Path(path).rglob("*.lance"):
        result[str(p)] = p.stat().st_mtime_ns
    return result


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------

class TestAddColumns:
    """add_columns 功能测试。"""

    def test_single_column(self, tmp_path: pathlib.Path):
        """单列追加，验证数据对齐。"""
        path = str(tmp_path / "ds")
        _create_dataset(path, num_fragments=1, rows_per_fragment=500, blob_size=64)

        add_columns(
            path,
            transform=lambda df: df.with_column(
                "score", df["id"].cast(daft.DataType.float64()) * 0.1,
            ),
            read_columns=["id"],
        )

        ds = lance.dataset(path)
        assert "score" in [f.name for f in ds.schema]

        t = ds.to_table(columns=["id", "score"])
        for i in range(t.num_rows):
            expected = t.column("id")[i].as_py() * 0.1
            assert abs(t.column("score")[i].as_py() - expected) < 1e-6

    def test_multiple_columns(self, tmp_path: pathlib.Path):
        """一次追加多列。"""
        path = str(tmp_path / "ds")
        _create_dataset(path, num_fragments=1, rows_per_fragment=500, blob_size=64)

        def multi_transform(df):
            df = df.with_column("score", df["id"].cast(daft.DataType.float64()) * 0.1)
            df = df.with_column("label", df["id"] % 3)
            return df

        add_columns(path, multi_transform, read_columns=["id"])

        ds = lance.dataset(path)
        col_names = [f.name for f in ds.schema]
        assert "score" in col_names
        assert "label" in col_names

        t = ds.to_table(columns=["id", "score", "label"])
        for i in range(t.num_rows):
            row_id = t.column("id")[i].as_py()
            assert abs(t.column("score")[i].as_py() - row_id * 0.1) < 1e-6
            assert t.column("label")[i].as_py() == row_id % 3

    def test_blob_zero_io(self, tmp_path: pathlib.Path):
        """文件级审计：追加列后旧 BLOB 文件未被修改。"""
        path = str(tmp_path / "ds")
        _create_dataset(path, num_fragments=2, rows_per_fragment=500, blob_size=4096)

        before = _snapshot_mtimes(path)
        assert len(before) > 0, "数据集应包含 .lance 文件"

        add_columns(
            path,
            transform=lambda df: df.with_column(
                "score", df["id"].cast(daft.DataType.float64()) * 0.1,
            ),
            read_columns=["id"],
        )

        after = _snapshot_mtimes(path)

        # 旧文件的 mtime 不应改变
        for filepath, mtime in before.items():
            assert filepath in after, f"旧文件被删除: {filepath}"
            assert after[filepath] == mtime, f"旧文件被修改: {filepath}"

        # 应有新文件产生
        new_files = set(after.keys()) - set(before.keys())
        assert len(new_files) > 0, "应有新的 .lance 文件产生"

    def test_multi_fragment(self, tmp_path: pathlib.Path):
        """多 Fragment 场景，验证跨 Fragment 对齐。"""
        path = str(tmp_path / "ds")
        _create_dataset(path, num_fragments=4, rows_per_fragment=500, blob_size=64)

        ds_before = lance.dataset(path)
        assert len(ds_before.get_fragments()) == 4

        add_columns(
            path,
            transform=lambda df: df.with_column(
                "score", df["id"].cast(daft.DataType.float64()) * 0.1,
            ),
            read_columns=["id"],
        )

        ds = lance.dataset(path)
        t = ds.to_table(columns=["id", "score"])
        assert t.num_rows == 2000  # 4 * 500

        for i in range(t.num_rows):
            expected = t.column("id")[i].as_py() * 0.1
            assert abs(t.column("score")[i].as_py() - expected) < 1e-6

    def test_conflict_retry(self, tmp_path: pathlib.Path):
        """用 _before_write_hook 注入并发 append，验证重试成功。"""
        path = str(tmp_path / "ds")
        _create_dataset(path, num_fragments=2, rows_per_fragment=500, blob_size=64)

        def concurrent_append():
            new_ids = pa.array(range(1000, 1500), type=pa.int64())
            new_blobs = pa.array([os.urandom(64) for _ in range(500)], type=pa.binary())
            new_table = pa.table({"id": new_ids, "blob": new_blobs})
            lance.write_dataset(new_table, path, mode="append")

        add_columns(
            path,
            transform=lambda df: df.with_column(
                "score", df["id"].cast(daft.DataType.float64()) * 0.1,
            ),
            read_columns=["id"],
            _before_write_hook=concurrent_append,
        )

        ds = lance.dataset(path)
        t = ds.to_table(columns=["id", "score"])

        # 原始 1000 行 + append 的 500 行 = 1500 行
        # 注意：重试是整体重跑，所以新 append 的行也会被处理
        assert t.num_rows == 1500

        for i in range(t.num_rows):
            expected = t.column("id")[i].as_py() * 0.1
            assert abs(t.column("score")[i].as_py() - expected) < 1e-6

    def test_no_conflict(self, tmp_path: pathlib.Path):
        """无冲突对照，验证正常路径。"""
        path = str(tmp_path / "ds")
        _create_dataset(path, num_fragments=2, rows_per_fragment=500, blob_size=64)

        result = add_columns(
            path,
            transform=lambda df: df.with_column(
                "score", df["id"].cast(daft.DataType.float64()) * 0.1,
            ),
            read_columns=["id"],
        )

        assert "version" in result
        assert "num_fragments" in result

        ds = lance.dataset(path)
        t = ds.to_table(columns=["id", "score"])
        assert t.num_rows == 1000

    def test_empty_table(self, tmp_path: pathlib.Path):
        """空表边界情况：0 行时 merge 不修改 schema，函数应正常返回不报错。"""
        path = str(tmp_path / "ds")
        table = pa.table({"id": pa.array([], type=pa.int64()),
                          "blob": pa.array([], type=pa.binary())})
        lance.write_dataset(table, path, mode="create")

        # 空表无 Fragment，write_lance(mode="merge") 不会修改 schema，
        # 但函数应正常完成不抛异常
        add_columns(
            path,
            transform=lambda df: df.with_column(
                "score", df["id"].cast(daft.DataType.float64()) * 0.1,
            ),
            read_columns=["id"],
        )

        ds = lance.dataset(path)
        assert ds.count_rows() == 0

    def test_no_new_columns_raises(self, tmp_path: pathlib.Path):
        """transform 不产生新列时抛 ValueError。"""
        path = str(tmp_path / "ds")
        _create_dataset(path, num_fragments=1, rows_per_fragment=100, blob_size=64)

        with pytest.raises(ValueError, match="没有产生任何新列"):
            add_columns(
                path,
                transform=lambda df: df,  # 不产生新列
                read_columns=["id"],
            )
