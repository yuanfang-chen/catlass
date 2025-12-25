# BatchedMatmul Example Readme

## 功能说明

- 算子功能：在同一批次中完成多组矩阵乘法计算，依次求解 \(C_i = A_i \times B_i\)。
- 计算公式：
  $$
    C_i = A_i \times B_i \quad (i = 0, 1, ..., \text{problemCount}-1)
  $$
  其中 \(A_i\)、\(B_i\) 与输出 \(C_i\) 分别对应每个批次的输入与结果。

## 参数说明

以下是本样例的运行参数：
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `problemCount` | 批次数量（每个批次一组矩阵乘） | - |
| `m` | 矩阵A的行数 | - |
| `n` | 矩阵B的列数 | - |
| `k` | 矩阵A的列数（同时为矩阵B的行数） | - |
| `deviceId` | 使用的NPU卡ID（默认0） | 在设备的NPU有效范围内 |

以下是BatchedMatmul所涉及的模板参数:

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 矩阵A的数据类型 | `int8_t` | `fp16_t` | `bfloat16_t` | `float` |
| `ElementB` | 矩阵B的数据类型 | `int8_t` | `fp16_t` | `bfloat16_t` | `float` |
| `ElementC` | 输出矩阵的数据类型 | `int32_t` | `fp16_t` | `float` |
| `LayoutA` | 矩阵A的排布方式 | `layout::RowMajor` | `layout::ColumnMajor` |
| `LayoutB` | 矩阵B的排布方式 | `layout::RowMajor` | `layout::ColumnMajor` |
| `LayoutC` | 输出矩阵的排布方式 | `layout::RowMajor` |

## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementC|
|-|-|-|
|`int8_t`|`int8_t`|`int32_t`|
|`fp16_t`|`fp16_t`|`fp16_t` / `bfloat16_t` / `float`|
|`bfloat16_t`|`bfloat16_t`|`fp16_t` / `bfloat16_t` / `float`|
|`float`|`float`|`fp16_t` / `bfloat16_t` / `float`|


## 代码组织
```
├── 01_batched_matmul
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── batched_matmul.cpp # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 01_batched_matmul
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。测试样例数据随机生成，尺寸从命令行输入。
```
cd output/bin
./01_batched_matmul 128 512 1024 2048 0
```
• 128：批次数量（problemCount）

• 512：矩阵m轴

• 1024：n轴

• 2048：k轴

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
