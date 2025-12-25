# FlashAttentionInfer Example Readme

## 功能说明

- 算子功能：完成 Flash Attention 推理，整体流程为 \(P=\mathrm{softmax}(Q \times K^\top)\)，再计算 \(O=P \times V\) 并按需要进行掩码和缩放。
- 计算公式：
  $$
    \begin{aligned}
    S &= Q \times K^\top \\
    P &= \mathrm{softmax}(S + \mathrm{mask}) \\
    O &= P \times V
    \end{aligned}
  $$
  其中 mask 可选，用于支持特定的注意力区域。

## 参数说明

### 运行参数
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `batch` | 批大小 | - |
| `qSeqlen` | Query 序列长度 | - |
| `kvSeqlen` | Key/Value 序列长度 | - |
| `numHeads` | Query 头数 | - |
| `kvHeads` | Key/Value 头数 | - |
| `embeddingSize` | 单头维度 | - |
| `isVariedLen` | 是否为变长场景（0/1） | - |
| `maskType` | 掩码类型：0 为无掩码，1 为使用外部掩码 | - |
| `--device` | 使用的 NPU 卡 ID（默认 0） | 在设备的 NPU 有效范围内 |
| `--dtype` | 计算精度，支持 `half` 或 `bf16` | 仅限 `half`、`bf16` |
| `--datapath` | 输入/校准数据目录（默认 `../../examples/23_flash_attention_infer/data`） | 目录下需包含 gen_data.py 生成的所有二进制文件 |

### 模板参数
| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementQ` | Q 的数据类型 | `fp16_t` | `bfloat16_t` |
| `ElementK` | K 的数据类型 | `fp16_t` | `bfloat16_t` |
| `ElementV` | V 的数据类型 | `fp16_t` | `bfloat16_t` |
| `ElementS` | 注意力得分累加类型 | `float` |
| `ElementP` | softmax 概率类型 | `fp16_t` | `bfloat16_t` |
| `ElementO` | 输出 O 的类型 | `fp16_t` | `bfloat16_t` |
| `ElementMask` | 掩码类型 | `fp16_t` | `bfloat16_t` |
| `ElementOTmp` | 中间 O（累加）类型 | `float` |
| `ElementUpdate` | 缩放更新类型 | `float` |
| `LayoutQ` | Q 的排布 | `layout::RowMajor` |
| `LayoutK` | K 的排布 | `layout::ColumnMajor` |
| `LayoutV` | V 的排布 | `layout::RowMajor` |
| `LayoutS` | 注意力得分排布 | `layout::RowMajor` |
| `LayoutP` | softmax 概率排布 | `layout::RowMajor` |
| `LayoutO` | 输出 O 排布 | `layout::RowMajor` |
| `LayoutMask` | 掩码排布 | `layout::RowMajor` |
| `LayoutOTmp` | 中间 O 排布 | `layout::RowMajor` |
| `LayoutUpdate` | 缩放更新排布 | `layout::RowMajor` |

## 约束说明

### 参数类型映射表:
|ElementQ|ElementK|ElementV|ElementP|ElementO|ElementMask|ElementS|ElementOTmp|ElementUpdate|
|-|-|-|-|-|-|-|-|-|
|`fp16_t`|`fp16_t`|`fp16_t`|`fp16_t`|`fp16_t`|`fp16_t`|`float`|`float`|`float`|
|`bfloat16_t`|`bfloat16_t`|`bfloat16_t`|`bfloat16_t`|`bfloat16_t`|`bfloat16_t`|`float`|`float`|`float`|

- <code>maskType</code> 为 1 时需要提供 <code>mask.bin</code>，为 0 时不加载掩码。
- <code>dtype</code> 仅支持 <code>half</code>、<code>bf16</code>，其它取值会直接返回错误。
- 运行前需确保 <code>--datapath</code> 目录下存在 <code>gen_data.py</code> 生成的 <code>q/k/v</code>、<code>mask</code>、<code>block_table</code> 等文件。

## 代码组织
```
├── 23_flash_attention_infer
│   ├── CMakeLists.txt     # CMake 编译文件
│   ├── README.md
│   ├── fai.cpp            # 主入口，解析参数并调用推理
│   ├── fai_kernel.cpp     # 核函数定义
│   ├── fai_tiling.cpp     # tiling 计算
│   ├── kernel_common.hpp  # 公共常量/结构定义
│   └── gen_data.py        # 数据生成脚本
```

## 使用示例
1. 生成测试数据（在样例目录执行）。
```
python3 gen_data.py 1 177 512 1 1 128 0 1 half 1 0 2048 0 0
```
• 1：batch  
• 177：qSeqlen  
• 512：kvSeqlen  
• 1：numHeads  
• 1：kvHeads  
• 128：embeddingSize  
• 0：isVariedLen（0 表示等长）  
• 1：maskType（使用掩码）  
• half：dtype  
• 1 / 0 / 2048 / 0 / 0：其余生成脚本参数保持默认示例

2. 编译样例并生成可执行文件。
```
bash scripts/build.sh 23_flash_attention_infer
```

3. 运行算子（需与数据生成时形状一致）。
```
cd output/bin
./23_flash_attention_infer 1 177 512 1 1 128 0 1 --device 0 --dtype half
```

执行结果如下，说明样例执行成功。
```
Compare success.
```
