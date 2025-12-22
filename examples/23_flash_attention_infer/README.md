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
<table class="tg" style="undefined;table-layout: fixed; width: 620px"><colgroup>
<col style="width: 120px">
<col style="width: 270px">
<col style="width: 230px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">参数名</th>
    <th class="tg-0pky">描述</th>
    <th class="tg-0pky">约束</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0pky"><code>batch</code></td>
    <td class="tg-0pky">批大小</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>qSeqlen</code></td>
    <td class="tg-0pky">Query 序列长度</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>kvSeqlen</code></td>
    <td class="tg-0pky">Key/Value 序列长度</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>numHeads</code></td>
    <td class="tg-0pky">Query 头数</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>kvHeads</code></td>
    <td class="tg-0pky">Key/Value 头数</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>embeddingSize</code></td>
    <td class="tg-0pky">单头维度</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>isVariedLen</code></td>
    <td class="tg-0pky">是否为变长场景（0/1）</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>maskType</code></td>
    <td class="tg-0pky">掩码类型：0 为无掩码，1 为使用外部掩码</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>--device</code></td>
    <td class="tg-0pky">使用的 NPU 卡 ID（默认 0）</td>
    <td class="tg-0pky">在设备的 NPU 有效范围内</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>--dtype</code></td>
    <td class="tg-0pky">计算精度，支持 <code>half</code> 或 <code>bf16</code></td>
    <td class="tg-0pky">仅限 <code>half</code>、<code>bf16</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>--datapath</code></td>
    <td class="tg-0pky">输入/校准数据目录（默认 <code>../../examples/23_flash_attention_infer/data</code>）</td>
    <td class="tg-0pky">目录下需包含 gen_data.py 生成的所有二进制文件</td>
  </tr>
</tbody>
</table>

### 模板参数
<table class="tg" style="undefined;table-layout: fixed; width: 620px"><colgroup>
<col style="width: 130px">
<col style="width: 250px">
<col style="width: 240px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">模板参数</th>
    <th class="tg-0pky">描述</th>
    <th class="tg-0pky">有效范围</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0pky"><code>ElementQ</code></td>
    <td class="tg-0pky">Q 的数据类型</td>
    <td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementK</code></td>
    <td class="tg-0pky">K 的数据类型</td>
    <td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementV</code></td>
    <td class="tg-0pky">V 的数据类型</td>
    <td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementS</code></td>
    <td class="tg-0pky">注意力得分累加类型</td>
    <td class="tg-0pky"><code>float</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementP</code></td>
    <td class="tg-0pky">softmax 概率类型</td>
    <td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementO</code></td>
    <td class="tg-0pky">输出 O 的类型</td>
    <td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementMask</code></td>
    <td class="tg-0pky">掩码类型</td>
    <td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementOTmp</code></td>
    <td class="tg-0pky">中间 O（累加）类型</td>
    <td class="tg-0pky"><code>float</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementUpdate</code></td>
    <td class="tg-0pky">缩放更新类型</td>
    <td class="tg-0pky"><code>float</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutQ</code></td>
    <td class="tg-0pky">Q 的排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutK</code></td>
    <td class="tg-0pky">K 的排布</td>
    <td class="tg-0pky"><code>layout::ColumnMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutV</code></td>
    <td class="tg-0pky">V 的排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutS</code></td>
    <td class="tg-0pky">注意力得分排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutP</code></td>
    <td class="tg-0pky">softmax 概率排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutO</code></td>
    <td class="tg-0pky">输出 O 排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutMask</code></td>
    <td class="tg-0pky">掩码排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutOTmp</code></td>
    <td class="tg-0pky">中间 O 排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutUpdate</code></td>
    <td class="tg-0pky">缩放更新排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
</tbody>
</table>

参数类型映射表:

<table class="tg" style="undefined;table-layout: fixed; width: 720px"><colgroup>
<col style="width: 120px">
<col style="width: 300px">
<col style="width: 300px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">模板参数</th>
    <th class="tg-0pky">场景1（FP16）</th>
    <th class="tg-0pky">场景2（BF16）</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0pky"><code>ElementQ</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementK</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementV</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementP</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementO</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementMask</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementS</code></td>
    <td class="tg-0pky"><code>float</code></td>
    <td class="tg-0pky"><code>float</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementOTmp</code></td>
    <td class="tg-0pky"><code>float</code></td>
    <td class="tg-0pky"><code>float</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementUpdate</code></td>
    <td class="tg-0pky"><code>float</code></td>
    <td class="tg-0pky"><code>float</code></td>
  </tr>
</tbody>
</table>

## 约束说明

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
