# GroupedMatmulSliceMPerTokenDequant Example Readme

## 功能说明

- 算子功能：对按 m 轴切分的分组执行 <code>int8</code> 矩阵乘法，并按 token 去量化得到 <code>bfloat16</code> 输出。
- 计算公式：
  $$
    C_i = \operatorname{Dequant}(A_i \times B_i, \text{scale}_i, \text{perTokenScale}) \\ (i = 0, 1, ..., \text{problemCount}-1)
  $$
  其中每组的 m 维长度由 <code>groupList</code> 确定，scale 按 token 作用。

## 参数说明

以下是本样例的运行参数：
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `problemCount` | 分组数量 | - |
| `m` | 矩阵A的行数（分组后累积） | - |
| `n` | 矩阵B的列数 | - |
| `k` | 矩阵A的列数（同时为矩阵B的行数） | - |
| `deviceId` | 使用的NPU卡ID（默认0） | 在设备的NPU有效范围内 |

以下是GroupedMatmulSliceMPerTokenDequant所涉及的模板参数:

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 矩阵A的数据类型 | `int8_t` |
| `ElementB` | 矩阵B的数据类型 | `int8_t` |
| `ElementC` | 累积与输出前的数据类型 | `int32_t` |
| `ElementD` | 去量化后的输出类型 | `bfloat16_t` |
| `ElementScale` | 列方向 scale 的数据类型 | `bfloat16_t` |
| `ElementPerTokenScale` | 行方向 per-token scale 的数据类型 | `bfloat16_t` |
| `LayoutA` | 矩阵A的排布方式 | `layout::RowMajor` | `layout::ColumnMajor` |
| `LayoutB` | 矩阵B的排布方式 | `layout::RowMajor` | `layout::ColumnMajor` |
| `LayoutD` | 输出矩阵的排布方式 | `layout::RowMajor` |
| `groupList` | m轴切分的累积列表 | 长度为`problemCount`的升序序列，元素位于`[0, m]`且最后一个元素等于`m` |

## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementC|
|-|-|-|
|`int8_t`|`int8_t`|`int32_t`|
|`fp16_t`|`fp16_t`|`fp16_t` / `bfloat16_t` / `float`|
|`bfloat16_t`|`bfloat16_t`|`fp16_t` / `bfloat16_t` / `float`|
|`float`|`float`|`fp16_t` / `bfloat16_t` / `float`|

### groupList 与 scale 约束
1. <strong>groupList</strong>：
   - <strong>长度约束</strong>：<code>groupList</code> 的长度必须等于 <code>problemCount</code>。
   - <strong>数值范围约束</strong>：每个元素位于 <code>[0, m]</code>，并按升序排列。
   - <strong>累积和约束</strong>：<code>groupList</code> 是 m 轴切分的累积列表，最后一个元素必须等于 <code>m</code>。第 i 组的 m 维范围是从 <code>groupList[i-1]</code>（第一组为 0）到 <code>groupList[i]</code>。
2. <strong>scale</strong>：长度为 <code>problemCount \times n</code>，与 B 的列数匹配。
3. <strong>perTokenScale</strong>：长度为 <code>m</code>，按行（token）缩放。

## 代码组织
```
├── 10_grouped_matmul_slice_m_per_token_dequant
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── grouped_matmul_slice_m_per_token_dequant.cpp # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 10_grouped_matmul_slice_m_per_token_dequant
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。切分信息由程序随机生成。
```
cd output/bin
./10_grouped_matmul_slice_m_per_token_dequant 128 512 1024 2048 0
```
• 128：分组数量（problemCount）

• 512：矩阵m轴

• 1024：n轴

• 2048：k轴

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
