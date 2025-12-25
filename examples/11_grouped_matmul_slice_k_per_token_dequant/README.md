# GroupedMatmulSliceKPerTokenDequant Example Readme

## 功能说明

- 算子功能：在 k 轴切分的分组场景下执行 <code>int8</code> 矩阵乘法，并按 token 去量化得到 <code>bfloat16</code> 输出。
- 计算公式：
  $$
    C_i = \operatorname{Dequant}(A_i \times B_i, \text{scale}_i, \text{perTokenScale}_i) \quad (i = 0, 1, ..., \text{problemCount}-1)
  $$
  各组的 k 维长度由 <code>groupList</code> 决定。

## 参数说明

以下是本样例的运行参数：
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `problemCount` | 分组数量 | - |
| `m` | 矩阵A的行数 | - |
| `n` | 矩阵B的列数 | - |
| `k` | 矩阵A的列数（各组 k 维度之和） | - |
| `deviceId` | 使用的NPU卡ID（默认0） | 在设备的NPU有效范围内 |

以下是GroupedMatmulSliceKPerTokenDequant所涉及的模板参数:

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 矩阵A的数据类型 | `int8_t` |
| `ElementB` | 矩阵B的数据类型 | `int8_t` |
| `ElementC` | 累积与输出前的数据类型 | `int32_t` |
| `ElementD` | 去量化后的输出类型 | `bfloat16_t` |
| `ElementScale` | 列方向 scale 的数据类型 | `bfloat16_t` |
| `ElementPerTokenScale` | 行方向 per-token scale 的数据类型 | `bfloat16_t` |
| `LayoutA` | 矩阵A的排布方式 | `layout::RowMajor` | `layout::ColumnMajor` | `layout::nZ` | `layout::zN` |
| `LayoutB` | 矩阵B的排布方式 | `layout::RowMajor` | `layout::ColumnMajor` | `layout::nZ` | `layout::zN` |
| `LayoutD` | 输出矩阵的排布方式 | `layout::RowMajor` |
| `groupList` | k轴切分的累积列表 | 长度为`problemCount`的升序序列，元素位于`[0, k]`且最后一个元素等于`k` |


## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementC|ElementD|ElementScale|ElementPerTokenScale|
|-|-|-|-|-|-|
|`int8_t`|`int8_t`|`int32_t`|`bfloat16_t`|`bfloat16_t`|`bfloat16_t`|


### groupList 与 scale 约束
1. <strong>groupList</strong>：
   - <strong>长度约束</strong>：<code>groupList</code> 的长度必须等于 <code>problemCount</code>。
   - <strong>数值范围约束</strong>：每个元素位于 <code>[0, k]</code>，并按升序排列。
   - <strong>累积和约束</strong>：<code>groupList</code> 是 k 轴切分的累积列表，最后一个元素必须等于 <code>k</code>。第 i 组的 k 维范围是从 <code>groupList[i-1]</code>（第一组为 0）到 <code>groupList[i]</code>。
2. <strong>scale</strong>：长度为 <code>problemCount x n</code>，对应每组的列方向缩放。
3. <strong>perTokenScale</strong>：长度为 <code>problemCount x m</code>，按 token（行）缩放。

## 代码组织
```
├── 11_grouped_matmul_slice_k_per_token_dequant
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── grouped_matmul_slice_k_per_token_dequant.cpp # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 11_grouped_matmul_slice_k_per_token_dequant
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。切分信息由程序随机生成。
```
cd output/bin
./11_grouped_matmul_slice_k_per_token_dequant 128 512 1024 2048 0
```
• 128：分组数量（problemCount）

• 512：矩阵m轴

• 1024：n轴

• 2048：k轴（各组k维度之和）

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
