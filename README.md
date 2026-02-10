# Daft + Lance 分布式列追加（Columnar Append）

## 0. Lance 核心概念（入门）

如果你是第一次接触 Lance，先看这一节。用一个具体例子来解释。

### Dataset（数据集）

Lance Dataset 就是一张表，存储在一个目录下。目录结构长这样：

```
my_table/
  _versions/          ← 版本快照（Manifest 文件）
    ...614.manifest   ← Version 1 的元数据
    ...613.manifest   ← Version 2 的元数据
    ...612.manifest   ← Version 3 的元数据
  data/               ← 实际数据文件（.lance 格式）
    aaa.lance         ← Fragment 0 的数据
    bbb.lance         ← Fragment 1 的数据
  _transactions/      ← 事务日志
    0-xxx.txn
    1-xxx.txn
```

关键特性：**Dataset 是版本化的**。每次写入（append、overwrite、merge）都会产生一个新版本，旧版本不会被删除。你可以随时读取任意历史版本。

### Fragment（数据碎片）

Fragment 是 Lance 的基本数据分片单位，类似于 Parquet 的 Row Group 或 Hive 的 Partition。

**每次写入操作会产生一个或多个 Fragment。** 例如：

```python
# 第一次写入 → 产生 Fragment 0
lance.write_dataset(table_a, "my_table", mode="create")

# 追加写入 → 产生 Fragment 1
lance.write_dataset(table_b, "my_table", mode="append")
```

此时表里有 2 个 Fragment，每个 Fragment 对应一个 `.lance` 数据文件：

```
Fragment 0: aaa.lance  (3 行: alice, bob, carol)
Fragment 1: bbb.lance  (3 行: dave, eve, frank)
```

**关键特性：一个 Fragment 可以由多个物理文件组成。** 这是列追加的基础。当你给 Fragment 追加新列时，新列会写成一个独立的 `.lance` 文件，然后 Fragment 同时指向旧文件和新文件：

```
加列前：
  Fragment 0 → [aaa.lance]          包含 id, name 两列

加列后：
  Fragment 0 → [aaa.lance, ccc.lance]   aaa 包含 id, name；ccc 只包含 score
                                         旧文件完全不动，只新增了 ccc.lance
```

### Manifest（清单/元数据）

Manifest 是 Dataset 某个版本的"目录"。它记录了：
- 这个版本的 Schema（有哪些列、什么类型）
- 这个版本包含哪些 Fragment
- 每个 Fragment 由哪些物理文件组成

**每个版本对应一个 Manifest 文件**（存在 `_versions/` 目录下）。

列追加的本质就是：**写一个新的 Manifest，让它指向旧的数据文件 + 新的列文件。** 旧的 Manifest 和旧的数据文件都不需要修改。

### 用实际文件演示

我们做了一个实验，过程如下：

**Step 1：创建表（Version 1）**

写入 3 行 `{id, name}`，产生 Fragment 0。

```
data/
  aaa.lance  (574 bytes)   ← Fragment 0: id + name
```

**Step 2：追加 3 行（Version 2）**

append 3 行，产生 Fragment 1。

```
data/
  aaa.lance  (574 bytes)   ← Fragment 0: id + name（不变）
  bbb.lance  (574 bytes)   ← Fragment 1: id + name（新增）
```

**Step 3：追加 score 列（Version 3）**

给两个 Fragment 各追加一个 score 列。旧文件不动，各新增一个小文件：

```
data/
  aaa.lance  (574 bytes)   ← Fragment 0 的 id + name（不变）
  ccc.lance  (279 bytes)   ← Fragment 0 的 score（新增，只有新列）
  bbb.lance  (574 bytes)   ← Fragment 1 的 id + name（不变）
  ddd.lance  (279 bytes)   ← Fragment 1 的 score（新增，只有新列）
```

Fragment 的指向关系变成了：

```
Fragment 0 → [aaa.lance, ccc.lance]   逻辑上是一张完整的 3 列表
Fragment 1 → [bbb.lance, ddd.lance]   逻辑上是一张完整的 3 列表
```

**读取时，Lance 自动把同一个 Fragment 的多个文件拼合成完整的行。** 用户感知不到底层是多个文件。

### 版本与时间旅行

每次写入都产生新版本，旧版本可以随时读取：

```python
ds_v1 = lance.dataset("my_table", version=1)  # 只有 3 行，只有 id + name
ds_v2 = lance.dataset("my_table", version=2)  # 6 行，只有 id + name
ds_v3 = lance.dataset("my_table", version=3)  # 6 行，有 id + name + score
```

旧版本的 Manifest 指向旧的文件集合，新版本的 Manifest 指向新的文件集合。**物理文件是共享的**——Version 2 和 Version 3 共享 `aaa.lance` 和 `bbb.lance`，只是 Version 3 额外引用了 `ccc.lance` 和 `ddd.lance`。

### 概念关系图

```
Dataset (一张表)
  ├── Version 1 (Manifest)
  │     └── Fragment 0 → [aaa.lance]
  │
  ├── Version 2 (Manifest)
  │     ├── Fragment 0 → [aaa.lance]        ← 共享物理文件
  │     └── Fragment 1 → [bbb.lance]
  │
  └── Version 3 (Manifest)
        ├── Fragment 0 → [aaa.lance, ccc.lance]  ← 一个 Fragment 多个文件
        └── Fragment 1 → [bbb.lance, ddd.lance]
```

### 为什么这对我们很重要

理解了上面的结构，就能理解为什么列追加可以做到"零 I/O"：

1. **旧的 `.lance` 文件（含 BLOB）完全不需要读取或修改**
2. **新列写成独立的小文件**
3. **只需要写一个新的 Manifest 把它们关联起来**

这就是 10TB 表加一列只需要写几百 MB 的原理。

---

## 1. 核心动机

我们目前的多模态平台在处理 TB 级数据时面临 **"BLOB 重写税"**。

* **现状**：现有的 `daft.write_lance` 仅支持 `append`（增量行）和 `overwrite`（全量重写）。
* **代价**：当我们需要为现有的 10TB 数据（包含大量视频/图像 BLOB）增加一个几百 MB 的 Embedding 列时，`overwrite` 模式强制系统重新读取并写回那 10TB 的 BLOB 数据。
* **目标**：在不破坏物理单表结构的前提下，实现 **"物理列追加"**——只将新列的二进制数据写入 S3，并修改 Lance 元数据（Manifest）将其链接到现有的 Fragment 上，从而避免对旧列数据的任何 I/O 操作。

---

## 2. 核心结论

**Daft 0.7.2 + Lance 2.0.0 已经具备列追加能力**，不需要从零开发。

通过 `write_lance(mode="merge")`，可以实现：
- 只写新列数据文件，旧 BLOB 文件零 I/O
- 行对齐正确，跨 Fragment 一致
- 支持分布式执行（通过 Daft 的 `map_groups` + Ray）

本项目在此基础上完成了：
1. Lance 底层能力的完整验证（单/多 Fragment、并发、中断、冲突）
2. 性能基准测试（overwrite vs merge）
3. 版本冲突自动重试逻辑
4. 简化的 `add_columns()` 封装接口

---

## 3. 技术原理

Lance 格式天然支持 **Columnar Evolution**。一个逻辑上的 `Fragment`（数据碎片）可以由分布在不同物理文件中的列组成。

**列追加的核心流程：**

```
1. 对齐 (Alignment)
   新列必须与原表的行索引（Row ID / Row Address）完美对齐

2. 写出 (Column-only Write)
   每个 Fragment 独立生成仅包含新列的 .lance 文件

3. 缝合 (Metadata Stitching)
   修改 Manifest，让原有 Fragment 指向新生成的列文件
```

**两条可用的底层链路：**

| 链路 | API | 对齐方式 | 适用场景 |
|------|-----|---------|---------|
| Lance 原生 | `fragment.merge_columns(udf)` | Fragment 内行序自动对齐 | 单机、UDF 计算 |
| Daft 集成 | `write_lance(mode="merge")` | 通过 `_rowaddr` hash join | 分布式、DataFrame 计算 |

---

## 4. 验证结果

### 4.1 Lance 底层能力验证（`poc_columnar_append.py`）

| 场景 | 原表大小 | 新列写入 | 旧文件修改 | 行对齐 |
|------|---------|---------|-----------|--------|
| 单 Fragment (10000行) | 39.22 MB | 312.7 KB (1文件) | 0 | 10000/10000 |
| 多 Fragment (4x3000行) | 47.06 MB | 376.0 KB (4文件) | 0 | 12000/12000 |

核心链路：`fragment.merge_columns` → `LanceOperation.Merge` → `LanceDataset.commit`

### 4.2 分布式场景验证（`poc_advanced_tests.py`）

| 验证项 | 结果 | 说明 |
|--------|------|------|
| 多线程并行 merge_columns | 通过 | 4 线程并发，0.061s 完成，行对齐正确 |
| 写入中断后数据完整性 | 通过 | 不 commit = 自动回滚，原表完全不受影响 |
| 版本冲突检测 | 通过 | Lance 检测到 Fragment 数量不一致，拒绝 commit |

关键发现：
- `merge_columns` 可以安全地并行执行，适合 Ray Worker 并发
- Lance 的原子性保证：不 commit 就等于自动回滚，磁盘上的孤立文件不影响数据一致性

### 4.3 Daft 端到端验证（`test_daft_merge_e2e.py`）

用 Daft 现有的 `mode="merge"` 给含 BLOB 的多 Fragment 表追加列：

| 指标 | 值 |
|------|-----|
| 原表 BLOB 数据 | 47.06 MB |
| 新列写入 | 94.6 KB (4文件) |
| 旧 .lance 文件修改 | 0 |
| 行对齐 | 12000/12000 |

**结论：Daft 现有的 `mode="merge"` 已经实现了 BLOB 零 I/O。**

### 4.4 性能基准（`benchmark_overwrite_vs_merge.py`）

BLOB 大小：4096 bytes/行，4 个 Fragment。

| 行数 | 数据集大小 | overwrite | merge | 加速比 |
|------|-----------|-----------|-------|--------|
| 3000 | 11.77 MB | 0.055 s | 冷启动* | - |
| 6000 | 23.53 MB | 0.122 s | 0.063 s | 1.9x |
| 12000 | 47.06 MB | 0.126 s | 0.043 s | 2.9x |
| 24000 | 94.12 MB | 0.216 s | 0.050 s | 4.3x |

*第一次 merge 包含 Daft 引擎冷启动开销（~2.8s），后续稳定在 0.04-0.06s。

### 4.4.1 大规模性能基准（`benchmark_scale.py`）

BLOB 大小：8 KB/行，每 Fragment 10000 行。

| 行数 | BLOB 总量 | overwrite | merge | 加速比 |
|------|-----------|-----------|-------|--------|
| 10,000 | 78 MB | 0.37 s | 冷启动* | - |
| 20,000 | 156 MB | 0.71 s | 0.05 s | 14.9x |
| 40,000 | 312 MB | 1.43 s | 0.06 s | 24.9x |
| 80,000 | 625 MB | 2.66 s | 0.16 s | 16.6x |
| 160,000 | 1.2 GB | 5.45 s | 0.28 s | 19.3x |

*第一次 merge 包含 Daft 引擎冷启动开销。

**关键趋势：**
- 数据规模增长 16x 时，overwrite 耗时增长 14.6x（线性），merge 耗时基本恒定
- 验证了 merge 耗时与全表 BLOB 大小基本无关
- 在 TB 级场景下差距会更加悬殊

### 4.5 版本冲突重试（`poc_conflict_retry.py`）

模拟场景：merge_columns 完成后、commit 前，另一个进程 append 了新行。

```
attempt 0: 基于版本 4 完成 4 个 Fragment 的 merge_columns
           → 并发 append 发生，版本变为 5，新增 Fragment 4
           → commit 失败: "reduced fragment count from 5 to 4"
           → 检测到新增 1 个 Fragment
           → 补做 Fragment 4 的 merge_columns
attempt 1: 基于版本 5 commit → 成功
```

最终结果：13000 行（含新 append 的 1000 行）全部有 embedding，对齐正确。

### 4.6 add_columns 封装接口（`poc_add_columns_api.py`）

| 测试 | 结果 |
|------|------|
| 基本功能（单列追加） | 通过 |
| 多列追加 | 通过 |
| 不指定 read_columns | 通过 |

---

## 5. 使用方法

### 方式一：直接使用 Daft mode="merge"

```python
import daft

# 读取时带上 fragment_id 和 _rowaddr
df = daft.read_lance(
    "s3://bucket/my_table",
    include_fragment_id=True,
    default_scan_options={"with_row_address": True},
)

# 只选需要的列（不选 blob，避免不必要的 I/O）
df = df.select("fragment_id", "_rowaddr", "id")

# 计算新列
df = df.with_column("embedding", my_model_udf(df["image"]))

# 写回（只写新列，不重写旧列）
df.write_lance("s3://bucket/my_table", mode="merge")
```

### 方式二：使用封装的 add_columns 接口

```python
from columnar_append import add_columns

# 一行搞定，自动处理 fragment_id/_rowaddr
add_columns(
    "s3://bucket/my_table",
    transform=lambda df: df.with_column("score", df["id"].cast(daft.DataType.float64()) * 0.1),
    read_columns=["id"],  # 只读 id 列，不读 blob
)
```

---

## 6. 关键挑战与解决方案

| 挑战 | 解决方案 | 验证状态 |
|------|---------|---------|
| BLOB 重写 | `mode="merge"` 只写新列文件 | 已验证 |
| 行对齐 | 通过 `_rowaddr` + `fragment_id` 保证 | 已验证 |
| S3 不可变性 | 新列写入独立文件，Manifest 引用新路径 | 已验证 |
| 原子性 | Lance commit 机制，不 commit = 自动回滚 | 已验证 |
| 版本冲突 | 增量重试：只对新增 Fragment 补做计算 | 已验证 |
| 分布式并发 | merge_columns 线程安全，可并行执行 | 已验证 |

---

## 7. 项目文件说明

| 文件 | 说明 |
|------|------|
| `columnar_append.py` | **正式模块**：封装的 `add_columns` 接口，含版本冲突自动重试 |
| `tests/unit/test_columnar_append.py` | `columnar_append.py` 的单元测试（8 个用例） |
| `benchmark_scale.py` | 大规模性能基准：10k~160k 行，overwrite vs merge |
| `benchmark_overwrite_vs_merge.py` | 早期性能基准：3k~24k 行 |
| `poc_columnar_append.py` | PoC：Lance 底层能力验证（单/多 Fragment） |
| `poc_advanced_tests.py` | PoC：进阶验证（并行、中断、版本冲突） |
| `poc_conflict_retry.py` | PoC：版本冲突自动重试逻辑 |
| `poc_add_columns_api.py` | PoC：封装的 add_columns 接口原型 |
| `test_daft_merge_e2e.py` | Daft mode="merge" 端到端验证 |
| `requirements.txt` | Python 依赖 |
| `.gitignore` | Git 忽略规则 |

---

## 8. Daft 源码写入链路分析

```
DataFrame.write_lance(mode="merge")
  ↓
dataframe.py:1615-1689  检测新列，路由到 merge 逻辑
  ↓
lance_merge_column.py:merge_columns_from_df()
  ↓
GroupFragmentMergeUDF  按 fragment_id 分组，每组调用 fragment.merge()
  ↓
lance.LanceOperation.Merge + LanceDataset.commit  原子提交
```

关键文件：
- `daft/dataframe/dataframe.py:1495-1706` — 公共 API 入口
- `daft/io/lance/lance_data_sink.py` — 写入 Sink（create/append/overwrite）
- `daft/io/lance/lance_merge_column.py` — merge 模式的核心实现
- `src/daft-writers/src/lance.rs` — Rust 层 Lance Writer

---

## 9. 后续工作建议

1. **将 `add_columns` 封装提交为 Daft PR**：当前实现是独立模块，可以集成到 Daft 的 `DataFrame` API 中
2. **真实 TB 级 + S3 + Ray 集群验证**：当前大规模测试在本地完成（最大 1.2 GB），需在生产环境验证
3. **版本冲突重试集成到 Daft**：当前重试逻辑在 `lance_merge_column.py` 中没有实现
4. **支持 UDF 模式的 merge**：当前 Daft 的 merge 需要预计算好新列，可以支持直接传 UDF
