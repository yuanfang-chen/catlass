# SingleCoreSplitKMatmul Example Readme

## 功能说明

- 算子功能：基于单核切 K 的矩阵乘 \(C = A \times B\)，在单核内对 K 轴分片以减小 L1 占用。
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
| `LayoutA` | 矩阵 A 排布 | `layout::RowMajor` | `layout::ColumnMajor` | `layout::zN` | `layout::nZ` |
| `LayoutB` | 矩阵 B 排布 | `layout::RowMajor` | `layout::ColumnMajor` | `layout::zN` | `layout::nZ` |
| `LayoutC` | 输出排布 | `layout::RowMajor` |

参数类型映射表:

| 模板参数 | 场景 | 类型取值 |
| --- | --- | --- |
| `ElementA`/`ElementB`/`ElementC` | 默认 | `fp16_t` |

## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementC|
|-|-|-|
|`fp16_t`|`fp16_t`|`fp16_t`|

## 代码组织
```
├── 34_single_core_splitk_matmul
│   ├── CMakeLists.txt         # CMake 编译文件
│   ├── README.md
│   └── single_core_splitk.cpp # 主程序
```

## 使用示例
1. 编译样例代码。
```
bash scripts/build.sh 34_single_core_splitk_matmul
```

2. 运行算子。
```
cd output/bin
./34_single_core_splitk_matmul 256 512 1024 0
```
• 256：矩阵 m 轴  
• 512：矩阵 n 轴  
• 1024：矩阵 k 轴  
• 0：Device ID（可选，默认 0）

执行结果如下，说明样例执行成功。
```
Compare success.
```
