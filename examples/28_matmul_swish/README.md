# MatmulSwish Example Readme

## 功能说明

- 算子功能：完成矩阵乘并对结果应用 Swish 激活，计算 \(D = \mathrm{Swish}(A \times B)\)。
- 计算公式：
  $$
    D_{m,n} = \mathrm{Swish}\left(\sum_{k} A_{m,k} \times B_{k,n}\right) = X \cdot \sigma(X),\; X=A\times B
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
| `ElementAccumulator` | 累加类型 | `float` |
| `ElementD` | 激活后输出类型 | `fp16_t` |
| `LayoutA` | 矩阵 A 排布 | `layout::RowMajor` |
| `LayoutB` | 矩阵 B 排布 | `layout::RowMajor` |
| `LayoutD` | 输出排布 | `layout::RowMajor` |


## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementD|ElementAccumulator|
|-|-|-|-|
|`fp16_t`|`fp16_t`|`fp16_t`|`float`|


## 代码组织
```
├── 28_matmul_swish
│   ├── CMakeLists.txt   # CMake 编译文件
│   ├── README.md
│   └── matmul_swish.cpp # 主程序
```

## 使用示例
1. 编译样例代码。
```
bash scripts/build.sh 28_matmul_swish
```

2. 运行算子。
```
cd output/bin
./28_matmul_swish 256 512 1024 0
```
• 256：矩阵 m 轴  
• 512：矩阵 n 轴  
• 1024：矩阵 k 轴  
• 0：Device ID（可选，默认 0）

执行结果如下，说明样例执行成功。
```
Compare success.
```
