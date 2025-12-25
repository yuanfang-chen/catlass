# QuantMatmul Example Readme

## 功能说明

- 算子功能：执行 <code>int8</code> 矩阵乘法并按 token 去量化，输出 <code>fp16</code> 结果。
- 计算公式：
  $$
    C = \operatorname{Dequant}(A \times B, \text{scale}, \text{perTokenScale})
  $$

## 参数说明

以下是本样例的运行参数：
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `m` | 矩阵A的行数 | - |
| `n` | 矩阵B的列数 | - |
| `k` | 矩阵A的列数（同时为矩阵B的行数） | - |
| `deviceId` | 使用的NPU卡ID（默认0） | 在设备的NPU有效范围内 |

以下是QuantMatmul所涉及的模板参数:

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 矩阵A的数据类型 | `int8_t` |
| `ElementB` | 矩阵B的数据类型 | `int8_t` |
| `ElementC` | 累积与输出前的数据类型 | `int32_t` |
| `ElementD` | 去量化后的输出类型 | `fp16_t` |
| `ElementScale` | 列方向 scale 的数据类型 | `fp16_t` |
| `ElementPerTokenScale` | 行方向 per-token scale 的数据类型 | `fp16_t` |
| `LayoutA` | 矩阵A的排布方式 | `layout::RowMajor` | `layout::ColumnMajor` | `layout::nZ` | `layout::zN` |
| `LayoutB` | 矩阵B的排布方式 | `layout::RowMajor` | `layout::ColumnMajor` | `layout::nZ` | `layout::zN` |
| `LayoutD` | 输出矩阵的排布方式 | `layout::RowMajor` |

## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementC|ElementD|ElementScale|ElementPerTokenScale|
|-|-|-|-|-|-|
|`int8_t`|`int8_t`|`int32_t`|`fp16_t`|`fp16_t`|`fp16_t`|

### scale 与 perTokenScale 约束
1. <strong>scale</strong>：长度为 <code>n</code>，与输出列数一致。
2. <strong>perTokenScale</strong>：长度为 <code>m</code>，按行（token）缩放。

## 代码组织
```
├── 12_quant_matmul
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── quant_matmul.cpp # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 12_quant_matmul
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。
```
cd output/bin
./12_quant_matmul 256 512 1024 0
```
• 256：矩阵m轴

• 512：n轴

• 1024：k轴

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
