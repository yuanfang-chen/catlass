# GroupedMatmulSliceMPerTokenDequantMoe Example Readme

## 功能说明

- 算子功能：对m轴切分的分组矩阵执行<code>int8</code>乘法并按token去量化，最终输出<code>fp16</code>结果。
- 计算公式：
  $$
    C_i = \operatorname{Dequant}(A_i \times B_i, \text{scale}_i) \quad (i = 0, 1, ..., \text{problemCount}-1)
  $$
  其中每组的m维长度由<code>groupList</code>确定，scale按token作用。

## 参数说明

### 运行参数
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
    <td class="tg-0pky">大于0的整数</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>m</code></td>
    <td class="tg-0pky">矩阵A的行数（分组后累积）</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>n</code></td>
    <td class="tg-0pky">矩阵B的列数</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>k</code></td>
    <td class="tg-0pky">矩阵A的列数（也是矩阵B的行数）</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>deviceId</code></td>
    <td class="tg-0pky">使用的NPU卡ID（默认0）</td>
    <td class="tg-0pky">在设备的NPU有效范围内</td>
  </tr>
</tbody>
</table>

### 模板参数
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
    <td class="tg-0pky"><code>ElementAcc</code></td>
    <td class="tg-0pky">中间累积的数据类型</td>
    <td class="tg-0pky"><code>int32_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementOut</code></td>
    <td class="tg-0pky">最终输出的数据类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ScaleType</code></td>
    <td class="tg-0pky">per-token scale 的类型与排布</td>
    <td class="tg-0pky"><code>float</code> 且 <code>layout::VectorLayout</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutA</code></td>
    <td class="tg-0pky">矩阵A的排布方式</td>
    <td class="tg-0pky"><code>layout::RowMajor</code> | <code>layout::ColumnMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutB</code></td>
    <td class="tg-0pky">矩阵B的排布方式</td>
    <td class="tg-0pky"><code>layout::RowMajor</code> | <code>layout::ColumnMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutC</code></td>
    <td class="tg-0pky">累积或输出矩阵的排布方式</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>groupList</code></td>
    <td class="tg-0pky">m轴切分的累积列表</td>
    <td class="tg-0pky">长度为<code>problemCount</code>的升序序列，最后一个元素等于<code>m</code></td>
  </tr>
</tbody>
</table>

## 约束说明

- <code>groupList</code> 长度等于 <code>problemCount</code>，元素单调非减且末元素为 <code>m</code>。
- per-token scale 的长度需与切分后的 m 轴一致，向量排布为 <code>layout::VectorLayout</code>。

## 代码组织
```
├── 07_grouped_matmul_slice_m_per_token_dequant_moe
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── grouped_matmul_slice_m_per_token_dequant_moe.cpp # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 07_grouped_matmul_slice_m_per_token_dequant_moe
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。
```
cd output/bin
./07_grouped_matmul_slice_m_per_token_dequant_moe 128 512 1024 2048 0
```
• 128：分组数量（problemCount）

• 512：矩阵m轴

• 1024：n轴

• 2048：k轴

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
