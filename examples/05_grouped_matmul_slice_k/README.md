# GroupedMatmulSliceK Example Readme

## 功能说明

- 算子功能：按 k 轴切分输入，完成每一组的矩阵乘法计算 $C_i = A \times B_i$，并将结果按批次写入输出。
- 计算公式：
  $$
    C_i = A \times B_i \quad (i = 0, 1, ..., \text{problemCount}-1)
  $$
  其中各组的 k 维长度由 `groupList` 决定，m 与 n 维度在各组保持一致。

## 参数说明

以下是本样例的运行参数：
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `problemCount` | 分组数量 | - |
| `m` | 矩阵乘中左矩阵A的行 | - |
| `n` | 矩阵乘中右矩阵B的列 | - |
| `k` | 矩阵乘中左矩阵A的列（各组k维度之和） | - |
| `deviceId` | 使用的NPU卡ID（默认0） | 在设备的NPU有效范围内 |

以下是GroupedMatmulSliceK所涉及的模板参数:

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 矩阵A的数据类型 | `int8_t` \| `fp16_t` \| `bfloat16_t` \| `float` |
| `ElementB` | 矩阵B的数据类型 | `int8_t` \| `fp16_t` \| `bfloat16_t` \| `float` |
| `ElementC` | 输出矩阵的数据类型 | `int32_t` \| `fp16_t` \| `float` |
| `LayoutA` | 矩阵A的排布方式 | `layout::RowMajor` \| `layout::ColumnMajor` |
| `LayoutB` | 矩阵B的排布方式 | `layout::RowMajor` \| `layout::ColumnMajor` |
| `LayoutC` | 输出矩阵的排布方式 | `layout::RowMajor` |
| `groupList` | k轴切分的累积列表 | 长度为`problemCount`的升序序列，元素位于`[0, k]`且最后一个元素等于`k` |

## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementC|
|-|-|-|
|`int8_t`|`int8_t`|`int32_t`|
|`fp16_t`|`fp16_t`|`fp16_t` \| `bfloat16_t` \| `float`|
|`bfloat16_t`|`bfloat16_t`|`fp16_t` \| `bfloat16_t` \| `float`|
|`float`|`float`|`fp16_t` \| `bfloat16_t` \| `float`|

**groupList**：
  - **长度约束**：`groupList` 的长度必须等于 `problemCount`。
  - **数值范围约束**：每个元素位于 `[0, k]`，并按升序排列。
  - **累积和约束**：`groupList` 是 k 轴切分的累积列表，最后一个元素必须等于 `k`。第 i 组的 k 维范围是从 `groupList[i-1]`（第一组为 0）到 `groupList[i]`。

## 代码组织
```
├── 05_grouped_matmul_slice_k
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── grouped_matmul_slice_k.cpp # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 05_grouped_matmul_slice_k
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。切分信息由程序随机生成。
```
cd output/bin
./05_grouped_matmul_slice_k 128 512 1024 2048 0
```
执行结果如下，说明样例执行成功。
```
Compare success.
```
