# OptimizedMatmul Example Readme

## 功能说明

- 算子功能：使用优化的调度与访存策略完成矩阵乘法，计算 \(C = A \times B\)。
- 计算公式：
  $$
    C_{m,n} = \sum_{k} A_{m,k} \times B_{k,n}
  $$

## 参数说明

以下是本样例的运行参数：
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `m` | 矩阵A的行数 | - |
| `n` | 矩阵B的列数 | - |
| `k` | 矩阵A的列数（同时为矩阵B的行数） | - |
| `deviceId` | 使用的NPU卡ID（默认0） | 在设备的NPU有效范围内 |

以下是OptimizedMatmul所涉及的模板参数:

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 矩阵A的数据类型 | `int8_t` | `fp16_t` | `bfloat16_t` | `float` |
| `ElementB` | 矩阵B的数据类型 | `int8_t` | `fp16_t` | `bfloat16_t` | `float` |
| `ElementC` | 输出矩阵的数据类型 | `int32_t` | `fp16_t` | `float` |
| `LayoutA` | 矩阵A的排布方式 | `layout::RowMajor` | `layout::ColumnMajor` | `layout::nZ` | `layout::zN` |
| `LayoutB` | 矩阵B的排布方式 | `layout::RowMajor` | `layout::ColumnMajor` | `layout::nZ` | `layout::zN` |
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
├── 06_optimized_matmul
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── optimized_matmul.cpp # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 06_optimized_matmul
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。测试样例数据随机生成。
```
cd output/bin
./06_optimized_matmul 128 512 1024 0
```
• 128：矩阵m轴

• 512：n轴

• 1024：k轴

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
