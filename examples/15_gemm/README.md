# Gemm Example Readme

## 功能说明

- 算子功能：支持带缩放与累加的矩阵乘法，计算 \(C = \alpha \times A \times B + \beta \times X\)。
- 计算公式：
  $$
    C_{m,n} = \alpha \sum_{k} A_{m,k} \times B_{k,n} + \beta \times X_{m,n}
  $$

## 参数说明

以下是本样例的运行参数：
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `m` | 矩阵A的行数 | - |
| `n` | 矩阵B的列数 | - |
| `k` | 矩阵A的列数（同时为矩阵B的行数） | - |
| `deviceId` | 使用的NPU卡ID（默认0） | 在设备的NPU有效范围内 |

以下是Gemm所涉及的模板参数:

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 矩阵A的数据类型 | `fp16_t` | `bfloat16_t` | `float` |
| `ElementB` | 矩阵B的数据类型 | `fp16_t` | `bfloat16_t` | `float` |
| `ElementC` | 输出矩阵和中间累积的数据类型 | `fp16_t` | `bfloat16_t` | `float` |
| `ElementX` | 加数 X 的数据类型 | `fp16_t` | `bfloat16_t` | `float` |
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

### padding 与缩放系数
1. <strong>对齐要求</strong>：工作区对齐系数需大于 0，本样例固定为 <code>128</code> 字节。
2. <strong>workspace</strong>：当 A/B 需要 padding 时，需预留对齐后大小的 workspace（步长按对齐值上取整）。
3. <strong>缩放系数</strong>：<code>\alpha</code> 与 <code>\beta</code> 为任意实数标量。

## 代码组织
```
├── 15_gemm
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── gemm.cpp # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 15_gemm
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。
```
cd output/bin
./15_gemm 256 512 1024 0
```
• 256：矩阵m轴

• 512：n轴

• 1024：k轴

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
