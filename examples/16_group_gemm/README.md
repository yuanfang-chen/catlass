# GroupGemm Example Readme

## 功能说明

- 算子功能：在一次调用中处理多组矩阵乘需求，依次求解 \(C_i = A_i \times B_i\)。
- 计算公式：
  $$
    C_i = A_i \times B_i \quad (i = 0, 1, ..., \text{groupCount}-1)
  $$

## 参数说明

以下是本样例的运行参数：
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `groupCount` | 分组数量 | - |
| `mList` | 各组矩阵A的行数列表 | 逗号分隔的`groupCount`个正整数 |
| `nList` | 各组矩阵B的列数列表 | 逗号分隔的`groupCount`个正整数 |
| `kList` | 各组矩阵A的列数（也即矩阵B的行数）列表 | 逗号分隔的`groupCount`个正整数 |
| `deviceId` | 使用的NPU卡ID（默认0） | 在设备的NPU有效范围内 |

以下是GroupGemm所涉及的模板参数:

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 矩阵A的数据类型 | `fp16_t` | `bfloat16_t` | `float` |
| `ElementB` | 矩阵B的数据类型 | `fp16_t` | `bfloat16_t` | `float` |
| `ElementC` | 输出矩阵及累积的数据类型 | `fp16_t` | `bfloat16_t` | `float` |
| `ElementBias` | 偏置与中间向量的数据类型 | `fp16_t` | `bfloat16_t` | `float` |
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

1. <strong>列表长度</strong>：<code>mList</code>、<code>nList</code>、<code>kList</code> 长度均需等于 <code>groupCount</code>。
2. <strong>对齐与 workspace</strong>：内部使用 <code>256</code> 字节对齐为 A/B 准备 workspace，需预留足够显存。

## 代码组织
```
├── 16_group_gemm
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── group_gemm.cpp     # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 16_group_gemm
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序（列表使用逗号分隔）。
```
cd output/bin
./16_group_gemm 2 128,256 256,128 512,768 0
```
• 2：分组数量（groupCount）

• 128,256：各组 m 轴

• 256,128：各组 n 轴

• 512,768：各组 k 轴

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
