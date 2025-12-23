# MLA Example Readme

## 功能说明

- 算子功能：实现多头注意力（MLA）核心计算，包括 QK 点积、掩码与 softmax 近似以及与 V 的乘法，输出注意力结果。
- 计算公式：
  $$
    P = \operatorname{softmax}(\operatorname{Mask}(Q \times K^T)) \, , \quad O = P \times V
  $$

## 参数说明

以下是本样例的运行参数：
<table class="tg" style="undefined;table-layout: fixed; width: 500px"><colgroup>
<col style="width: 120px">
<col style="width: 200px">
<col style="width: 180px">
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
    <td class="tg-0pky">批次大小</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>seqLen</code></td>
    <td class="tg-0pky">序列长度</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>headDim</code></td>
    <td class="tg-0pky">单头嵌入维度</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>deviceId</code></td>
    <td class="tg-0pky">使用的NPU卡ID（默认0）</td>
    <td class="tg-0pky">在设备的NPU有效范围内</td>
  </tr>
</tbody>
</table>

以下是MLA所涉及的模板参数:

<table class="tg" style="undefined;table-layout: fixed; width: 500px"><colgroup>
<col style="width: 120px">
<col style="width: 180px">
<col style="width: 200px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">模板参数</th>
    <th class="tg-0pky">描述</th>
    <th class="tg-0pky">有效范围</th>
  </tr></thead>
<tbody>
  <tr><td class="tg-0pky"><code>ElementQ</code></td><td class="tg-0pky">Query 数据类型</td><td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code></td></tr>
  <tr><td class="tg-0pky"><code>ElementK</code></td><td class="tg-0pky">Key 数据类型</td><td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code></td></tr>
  <tr><td class="tg-0pky"><code>ElementV</code></td><td class="tg-0pky">Value 数据类型</td><td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code></td></tr>
  <tr><td class="tg-0pky"><code>ElementScore</code></td><td class="tg-0pky">注意力得分/中间累积类型</td><td class="tg-0pky"><code>float</code></td></tr>
  <tr><td class="tg-0pky"><code>ElementMask</code></td><td class="tg-0pky">掩码类型</td><td class="tg-0pky"><code>float</code></td></tr>
  <tr><td class="tg-0pky"><code>ElementO</code></td><td class="tg-0pky">输出结果类型</td><td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code></td></tr>
  <tr><td class="tg-0pky"><code>LayoutQ</code></td><td class="tg-0pky">Q 的排布方式</td><td class="tg-0pky"><code>layout::RowMajor</code></td></tr>
  <tr><td class="tg-0pky"><code>LayoutK</code></td><td class="tg-0pky">K 的排布方式</td><td class="tg-0pky"><code>layout::RowMajor</code></td></tr>
  <tr><td class="tg-0pky"><code>LayoutV</code></td><td class="tg-0pky">V 的排布方式</td><td class="tg-0pky"><code>layout::RowMajor</code></td></tr>
  <tr><td class="tg-0pky"><code>LayoutO</code></td><td class="tg-0pky">输出的排布方式</td><td class="tg-0pky"><code>layout::RowMajor</code></td></tr>
</tbody>
</table>

参数类型映射表（仅展示Element类型）:

<table class="tg" style="undefined;table-layout: fixed; width: 700px"><colgroup>
<col style="width: 120px">
<col style="width: 110px">
<col style="width: 110px">
<col style="width: 110px">
<col style="width: 110px">
<col style="width: 110px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">模板参数</th>
    <th class="tg-0pky">场景1</th>
    <th class="tg-0pky">场景2</th>
    <th class="tg-0pky">场景3</th>
    <th class="tg-0pky">场景4</th>
    <th class="tg-0pky">场景5</th>
  </tr></thead>
<tbody>
  <tr><td class="tg-0pky"><code>ElementQ</code></td><td class="tg-0pky"><code>fp16_t</code></td><td class="tg-0pky"><code>bfloat16_t</code></td><td class="tg-0pky"><code>fp16_t</code></td><td class="tg-0pky"><code>bfloat16_t</code></td><td class="tg-0pky"><code>fp16_t</code></td></tr>
  <tr><td class="tg-0pky"><code>ElementK</code></td><td class="tg-0pky"><code>fp16_t</code></td><td class="tg-0pky"><code>bfloat16_t</code></td><td class="tg-0pky"><code>fp16_t</code></td><td class="tg-0pky"><code>bfloat16_t</code></td><td class="tg-0pky"><code>fp16_t</code></td></tr>
  <tr><td class="tg-0pky"><code>ElementV</code></td><td class="tg-0pky"><code>fp16_t</code></td><td class="tg-0pky"><code>bfloat16_t</code></td><td class="tg-0pky"><code>fp16_t</code></td><td class="tg-0pky"><code>bfloat16_t</code></td><td class="tg-0pky"><code>fp16_t</code></td></tr>
  <tr><td class="tg-0pky"><code>ElementScore</code></td><td class="tg-0pky"><code>float</code></td><td class="tg-0pky"><code>float</code></td><td class="tg-0pky"><code>float</code></td><td class="tg-0pky"><code>float</code></td><td class="tg-0pky"><code>float</code></td></tr>
  <tr><td class="tg-0pky"><code>ElementO</code></td><td class="tg-0pky"><code>fp16_t</code></td><td class="tg-0pky"><code>bfloat16_t</code></td><td class="tg-0pky"><code>fp16_t</code></td><td class="tg-0pky"><code>bfloat16_t</code></td><td class="tg-0pky"><code>fp16_t</code></td></tr>
</tbody>
</table>

## 约束说明

无。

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
