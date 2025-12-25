# MLA Example Readme

## 功能说明

- 算子功能：实现多头注意力（MLA）核心计算，包括 QK 点积、掩码与 softmax 近似以及与 V 的乘法，输出注意力结果。
- 计算公式：
  $$
    P = \operatorname{softmax}(\operatorname{Mask}(Q \times K^T)) \, , \quad O = P \times V
  $$

## 参数说明

以下是本样例的运行参数：
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `batch` | 批次大小 | - |
| `seqLen` | 序列长度 | - |
| `headDim` | 单头嵌入维度 | - |
| `deviceId` | 使用的NPU卡ID（默认0） | 在设备的NPU有效范围内 |

以下是MLA所涉及的模板参数:

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementQ` | Query 数据类型 | `fp16_t` | `bfloat16_t` |
| `ElementK` | Key 数据类型 | `fp16_t` | `bfloat16_t` |
| `ElementV` | Value 数据类型 | `fp16_t` | `bfloat16_t` |
| `ElementScore` | 注意力得分/中间累积类型 | `float` |
| `ElementMask` | 掩码类型 | `float` |
| `ElementO` | 输出结果类型 | `fp16_t` | `bfloat16_t` |
| `LayoutQ` | Q 的排布方式 | `layout::RowMajor` |
| `LayoutK` | K 的排布方式 | `layout::RowMajor` |
| `LayoutV` | V 的排布方式 | `layout::RowMajor` |
| `LayoutO` | 输出的排布方式 | `layout::RowMajor` |

### 参数类型映射表:
|ElementQ|ElementK|ElementV|ElementScore|ElementO|
|-|-|-|-|-|
|`fp16_t`|`fp16_t`|`fp16_t`|`float`|`fp16_t`|
|`bfloat16_t`|`bfloat16_t`|`bfloat16_t`|`float`|`bfloat16_t`|

## 约束说明

### 参数类型映射表:
|ElementQ|ElementK|ElementV|ElementScore|ElementO|
|-|-|-|-|-|
|`fp16_t`|`fp16_t`|`fp16_t`|`float`|`fp16_t`|
|`bfloat16_t`|`bfloat16_t`|`bfloat16_t`|`float`|`bfloat16_t`|

## 代码组织
```
├── 19_mla
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   ├── mla.cpp            # 样例入口
│   ├── mla_kernel.cpp     # 内核实现
│   └── 其它辅助文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 19_mla
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。
```
cd output/bin
./19_mla 1 128 128 0
```
• 1：batch

• 128：seqLen

• 128：headDim

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
