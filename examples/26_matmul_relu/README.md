# MatmulRelu Example Readme

## 功能说明

- 算子功能：完成矩阵乘并对结果应用 ReLU 激活，计算 \(D = \mathrm{ReLU}(A \times B)\)。
- 计算公式：
  $$
    D_{m,n} = \max\left(0,\; \sum_{k} A_{m,k} \times B_{k,n}\right)
  $$

## 参数说明

### 运行参数
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `m` | 矩阵 A 的行数 | - |
| `n` | 矩阵 B 的列数 | - |
| `k` | 矩阵 A 的列数（矩阵 B 的行数） | - |
| `deviceId` | NPU 卡 ID（默认 0） | 在设备的 NPU 有效范围内 |

### 模板参数
| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 矩阵 A 类型 | `fp16_t` |
| `ElementB` | 矩阵 B 类型 | `fp16_t` |
| `ElementC` | 输出矩阵类型 | `fp16_t` |
| `LayoutA` | 矩阵 A 排布 | `layout::RowMajor` | `layout::ColumnMajor` | `layout::zN` | `layout::nZ` |
| `LayoutB` | 矩阵 B 排布 | `layout::RowMajor` | `layout::ColumnMajor` | `layout::zN` | `layout::nZ` |
| `LayoutC` | 输出矩阵排布 | `layout::RowMajor` |

## 约束说明
### 参数类型映射表:
|ElementA|ElementB|ElementC|
|-|-|-|
|`fp16_t`|`fp16_t`|`float`|
- 当 <code>LayoutA</code> 或 <code>LayoutB</code> 为 <code>layout::RowMajor</code>/<code>layout::ColumnMajor</code> 时，会按 512 字节对齐（块状 Padding）将输入搬入 L1，以满足硬件对齐要求；<code>layout::zN</code>/<code>layout::nZ</code> 不进行额外 Padding。
- 若 <code>LayoutA</code> 与 <code>LayoutB</code> 同为 <code>layout::ColumnMajor</code>，算子自动选择更优的 tile 形状（<code>L1TileShape=256×128×256</code>）以提升性能。

## 代码组织
```
├── 26_matmul_relu
│   ├── CMakeLists.txt   # CMake 编译文件
│   ├── README.md
│   └── matmul_relu.cpp  # 主程序
```

## 使用示例
1. 编译样例代码。
```
bash scripts/build.sh 26_matmul_relu
```

2. 运行算子。
```
cd output/bin
./26_matmul_relu 256 512 1024 0
```
• 256：矩阵 m 轴  
• 512：矩阵 n 轴  
• 1024：矩阵 k 轴  
• 0：Device ID（可选，默认 0）

执行结果如下，说明样例执行成功。
```
Compare success.
```
