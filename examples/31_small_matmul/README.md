# SmallMatmul Example Readme

## 功能说明

- 算子功能：面向小形状场景的矩阵乘 C = A × B，减少标量开销并保持单核高效执行。
- 计算公式：
  $$
    C_{m,n} = \sum_{k} A_{m,k} \times B_{k,n}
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
| `LayoutA` | 矩阵 A 排布 | `layout::RowMajor` | `layout::ColumnMajor` |
| `LayoutB` | 矩阵 B 排布 | `layout::RowMajor` | `layout::ColumnMajor` |
| `LayoutC` | 输出排布 | `layout::RowMajor` |

## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementC|
|-|-|-|
|`fp16_t`|`fp16_t`|`fp16_t`|

- 仅适用于小形状，需满足以下约束：
  $$
  \lceil m / 128 \rceil \times \lceil n / 256 \rceil \leq \text{aicCoreNum}, \quad k \leq 256
  $$

## 代码组织
```
├── 31_small_matmul
│   ├── CMakeLists.txt   # CMake 编译文件
│   ├── README.md
│   └── small_matmul.cpp # 主程序
```

## 使用示例
1. 编译样例代码。
```
bash scripts/build.sh 31_small_matmul
```

2. 运行算子（需满足形状约束）。
```
cd output/bin
./31_small_matmul 256 1024 256 0
```
• 256：矩阵 m 轴  
• 1024：矩阵 n 轴  
• 256：矩阵 k 轴  
• 0：Device ID（可选，默认 0）

执行结果如下，说明样例执行成功。
```
Compare success.
```
