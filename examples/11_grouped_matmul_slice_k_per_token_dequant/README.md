# GroupedMatmulSliceKPerTokenDequant Example Readme

## 功能说明

- 算子功能：在 k 轴切分的分组场景下执行 <code>int8</code> 矩阵乘法，并按 token 去量化得到 <code>bfloat16</code> 输出。
- 计算公式：
  $$
    C_i = \operatorname{Dequant}(A_i \times B_i, \text{scale}_i, \text{perTokenScale}_i) \quad (i = 0, 1, ..., \text{problemCount}-1)
  $$
  各组的 k 维长度由 <code>groupList</code> 决定。

## 参数说明

以下是本样例的运行参数：
<table class="tg" style="undefined;table-layout: fixed; width: 500px"><colgroup>
<col style="width: 100px">
<col style="width: 200px">
<col style="width: 200px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">参数名</th>
    <th class="tg-0pky">描述</th>
    <th class="tg-0pky">约束</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0pky"><code>problemCount</code></td>
    <td class="tg-0pky">分组数量</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>m</code></td>
    <td class="tg-0pky">矩阵A的行数</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>n</code></td>
    <td class="tg-0pky">矩阵B的列数</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>k</code></td>
    <td class="tg-0pky">矩阵A的列数（各组 k 维度之和）</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>deviceId</code></td>
    <td class="tg-0pky">使用的NPU卡ID（默认0）</td>
    <td class="tg-0pky">在设备的NPU有效范围内</td>
  </tr>
</tbody>
</table>

以下是GroupedMatmulSliceKPerTokenDequant所涉及的模板参数:

<table class="tg" style="undefined;table-layout: fixed; width: 500px"><colgroup>
<col style="width: 100px">
<col style="width: 200px">
<col style="width: 200px">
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
    <td class="tg-0pky">矩阵A的数据类型</td>
    <td class="tg-0pky"><code>int8_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky">矩阵B的数据类型</td>
    <td class="tg-0pky"><code>int8_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky">累积与输出前的数据类型</td>
    <td class="tg-0pky"><code>int32_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementD</code></td>
    <td class="tg-0pky">去量化后的输出类型</td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementScale</code></td>
    <td class="tg-0pky">列方向 scale 的数据类型</td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementPerTokenScale</code></td>
    <td class="tg-0pky">行方向 per-token scale 的数据类型</td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutA</code></td>
    <td class="tg-0pky">矩阵A的排布方式</td>
    <td class="tg-0pky"><code>layout::RowMajor</code> | <code>layout::ColumnMajor</code> | <code>layout::nZ</code> | <code>layout::zN</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutB</code></td>
    <td class="tg-0pky">矩阵B的排布方式</td>
    <td class="tg-0pky"><code>layout::RowMajor</code> | <code>layout::ColumnMajor</code> | <code>layout::nZ</code> | <code>layout::zN</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutD</code></td>
    <td class="tg-0pky">输出矩阵的排布方式</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>groupList</code></td>
    <td class="tg-0pky">k轴切分的累积列表</td>
    <td class="tg-0pky">长度为<code>problemCount</code>的升序序列，元素位于<code>[0, k]</code>且最后一个元素等于<code>k</code></td>
  </tr>
</tbody>
</table>

参数类型映射表（仅展示Element类型）:

<table class="tg" style="undefined;table-layout: fixed; width: 700px"><colgroup>
<col style="width: 110px">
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
  <tr>
    <td class="tg-0pky"><code>ElementA</code></td>
    <td class="tg-0pky"><code>int8_t</code></td>
    <td class="tg-0pky"><code>int8_t</code></td>
    <td class="tg-0pky"><code>int8_t</code></td>
    <td class="tg-0pky"><code>int8_t</code></td>
    <td class="tg-0pky"><code>int8_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky"><code>int8_t</code></td>
    <td class="tg-0pky"><code>int8_t</code></td>
    <td class="tg-0pky"><code>int8_t</code></td>
    <td class="tg-0pky"><code>int8_t</code></td>
    <td class="tg-0pky"><code>int8_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky"><code>int32_t</code></td>
    <td class="tg-0pky"><code>int32_t</code></td>
    <td class="tg-0pky"><code>int32_t</code></td>
    <td class="tg-0pky"><code>int32_t</code></td>
    <td class="tg-0pky"><code>int32_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementD</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementScale</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementPerTokenScale</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
</tbody>
</table>

## 约束说明

### groupList 与 scale 约束
1. <strong>groupList</strong>：长度等于 <code>problemCount</code>，升序且最后一个元素为 <code>k</code>。
2. <strong>scale</strong>：长度为 <code>problemCount \times n</code>，对应每组的列方向缩放。
3. <strong>perTokenScale</strong>：长度为 <code>problemCount \times m</code>，按 token（行）缩放。

## 代码组织
```
├── 11_grouped_matmul_slice_k_per_token_dequant
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── grouped_matmul_slice_k_per_token_dequant.cpp # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 11_grouped_matmul_slice_k_per_token_dequant
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。切分信息由程序随机生成。
```
cd output/bin
./11_grouped_matmul_slice_k_per_token_dequant 128 512 1024 2048 0
```
• 128：分组数量（problemCount）

• 512：矩阵m轴

• 1024：n轴

• 2048：k轴（各组k维度之和）

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
