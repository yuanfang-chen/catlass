# W4A8MatmulMSD Example Readme

## 功能说明

- 算子场景：权重与激活均为 4bit 量化的数据，利用多尺度（per-group & per-token）反量化系数恢复精度后执行矩阵乘。
- 计算流程概述：
  1. 将激活/权重 int4 解码为 int8。
  2. 按 <code>kGroupSize</code> 切分 K 轴，结合 per-group & per-channel scale 以及 per-token scale 进行反量化。
  3. 完成矩阵乘并累加 bias，输出融合后的结果。

## 参数说明

### 运行参数
（当前目录仅提供数据生成脚本，算子入口接入时可复用同名参数。）

<table class="tg" style="undefined;table-layout: fixed; width: 600px"><colgroup>
<col style="width: 150px">
<col style="width: 230px">
<col style="width: 220px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">参数名</th>
    <th class="tg-0pky">描述</th>
    <th class="tg-0pky">约束</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0pky"><code>kGroupSize</code></td>
    <td class="tg-0pky">K 轴分组大小</td>
    <td class="tg-0pky"><code>k % kGroupSize == 0</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>m</code></td>
    <td class="tg-0pky">矩阵 A 行数</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>n</code></td>
    <td class="tg-0pky">矩阵 B 列数</td>
    <td class="tg-0pky">需为偶数，建议 64 对齐以便打包</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>k</code></td>
    <td class="tg-0pky">矩阵 A 列数/矩阵 B 行数</td>
    <td class="tg-0pky">需为偶数，建议 16 对齐以便打包</td>
  </tr>
</tbody>
</table>

### 模板参数
（根据数据格式推导的期望模板定义，实际算子可按需调整）

<table class="tg" style="undefined;table-layout: fixed; width: 620px"><colgroup>
<col style="width: 150px">
<col style="width: 220px">
<col style="width: 250px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">模板参数</th>
    <th class="tg-0pky">描述</th>
    <th class="tg-0pky">有效范围</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0pky"><code>ElementA</code></td>
    <td class="tg-0pky">激活解码后类型</td>
    <td class="tg-0pky"><code>int8_t</code>（由 int4 解码）</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky">权重解码后类型</td>
    <td class="tg-0pky"><code>int8_t</code>（由 int4 解码）</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky">输出/累加类型</td>
    <td class="tg-0pky"><code>fp16_t</code> 或 <code>float</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutA</code></td>
    <td class="tg-0pky">激活排布</td>
    <td class="tg-0pky"><code>layout::nZ</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutB</code></td>
    <td class="tg-0pky">权重排布</td>
    <td class="tg-0pky"><code>layout::nZ</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutC</code></td>
    <td class="tg-0pky">输出排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
</tbody>
</table>

参数类型映射表:

<table class="tg" style="undefined;table-layout: fixed; width: 520px"><colgroup>
<col style="width: 200px">
<col style="width: 150px">
<col style="width: 170px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">模板参数</th>
    <th class="tg-0pky">场景</th>
    <th class="tg-0pky">类型取值</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0pky"><code>ElementA</code>/<code>ElementB</code></td>
    <td class="tg-0pky">量化输入</td>
    <td class="tg-0pky"><code>int8_t</code>（由 int4 解码）</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky">输出</td>
    <td class="tg-0pky"><code>fp16_t</code> 或 <code>float</code></td>
  </tr>
</tbody>
</table>

## 约束说明

- 不支持转置（<code>transA</code>、<code>transB</code> 必须为 0）。
- <code>k</code> 与 <code>n</code> 需为偶数，且 <code>k % kGroupSize == 0</code>；建议 <code>k</code> 能被 16 整除、<code>n</code> 能被 64 整除以满足打包。

## 代码组织
```
├── 36_w4a8_matmul_msd
│   ├── gen_data.py   # 数据与标杆生成
│   └── README.md
```

## 使用示例
当前目录仅提供数据生成脚本，可结合生成的数据接入实际算子。

1. 生成测试数据（在样例目录执行）。
```
python3 gen_data.py 64 256 128 512
```
• 64：kGroupSize  
• 256：m 轴  
• 128：n 轴  
• 512：k 轴  

生成的 <code>data</code> 目录包含 <code>inputA.dat</code>、<code>inputB.dat</code>、<code>inputBias.dat</code>、<code>inputScale.dat</code>、<code>inputPerTokenScale.dat</code> 与 <code>expected.dat</code>，可用于后续算子校验。
