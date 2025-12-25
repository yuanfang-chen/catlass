# W8A16Matmul Example Readme

## 功能说明

- 算子功能：对权重 B 进行 int8 反量化（per-tensor），转换为 FP16 后与 FP16 的 A 做矩阵乘，输出 FP16。
- 计算公式：
  $$
    B' = (B_{\text{int8}} + \text{deqZeroPoint}) \times \text{deqScalar},\quad
    C_{m,n} = \sum_{k} A_{m,k} \times B'_{k,n}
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
| `ElementPrologueB` | B 的量化存储类型 | `int8_t` |
| `ElementB` | 反量化后 B 的计算类型 | `fp16_t` |
| `ElementC` | 输出矩阵类型 | `fp16_t` |
| `LayoutA` | 矩阵 A 排布 | `layout::RowMajor` | `layout::ColumnMajor` |
| `LayoutPrologueB` | B 的量化数据排布 | `layout::RowMajor` |
| `LayoutB` | 反量化后 B 排布 | `layout::RowMajor` | `layout::ColumnMajor` |
| `LayoutC` | 输出排布 | `layout::RowMajor` |

## 约束说明

### 参数类型映射表:
|ElementPrologueB|ElementA|ElementB|ElementC|
|-|-|-|-|
|`int8_t`|`fp16_t`|`fp16_t`|`fp16_t`|

- 当前实现仅支持 RowMajor/ColumnMajor 排布；权重输入必须为 int8 量化格式，反量化参数固定为 <code>deqScalar=1.5</code>、<code>deqZeroPoint=0.1</code>（如需修改需调整源码）。
- 反量化采用 per-tensor（单尺度）模式；若输入为 ColumnMajor，会自动选择更优 tile 形状以保证性能。

## 代码组织
```
├── 30_w8a16_matmul
│   ├── CMakeLists.txt     # CMake 编译文件
│   ├── README.md
│   └── w8a16_matmul.cpp   # 主程序
```

## 使用示例
1. 编译样例代码。
```
bash scripts/build.sh 30_w8a16_matmul
```

2. 运行算子。
```
cd output/bin
./30_w8a16_matmul 256 512 1024 0
```
• 256：矩阵 m 轴  
• 512：矩阵 n 轴  
• 1024：矩阵 k 轴  
• 0：Device ID（可选，默认 0）

执行结果如下，说明样例执行成功。
```
Compare success.
```
