# GroupedMatmulSliceK Example Readme

## 功能说明

- 算子功能：按 k 轴切分输入，完成每一组的矩阵乘法计算 \(C_i = A \times B_i\)，并将结果按批次写入输出。
- 计算公式：
  $$
    C_i = A \times B_i \quad (i = 0, 1, ..., \text{problemCount}-1)
  $$
  其中各组的 k 维长度由 <code>groupList</code> 决定，m 与 n 维度在各组保持一致。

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
    <td class="tg-0pky">矩阵乘中左矩阵A的行</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>n</code></td>
    <td class="tg-0pky">矩阵乘中右矩阵B的列</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>k</code></td>
    <td class="tg-0pky">矩阵乘中左矩阵A的列（各组k维度之和）</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>deviceId</code></td>
    <td class="tg-0pky">使用的NPU卡ID（默认0）</td>
    <td class="tg-0pky">在设备的NPU有效范围内</td>
  </tr>
</tbody>
</table>

以下是GroupedMatmulSliceK所涉及的模板参数:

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
    <td class="tg-0pky"><code>int8_t</code> | <code>fp16_t</code> | <code>bfloat16_t</code> | <code>float</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky">矩阵B的数据类型</td>
    <td class="tg-0pky"><code>int8_t</code> | <code>fp16_t</code> | <code>bfloat16_t</code> | <code>float</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky">输出矩阵的数据类型</td>
    <td class="tg-0pky"><code>int32_t</code> | <code>fp16_t</code> | <code>float</code></td>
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
<col style="width: 100px">
<col style="width: 120px">
<col style="width: 120px">
<col style="width: 120px">
<col style="width: 120px">
<col style="width: 120px">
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
    <td class="tg-0pky"><code>float</code></td>
    <td class="tg-0pky"><code>int8_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky"><code>float</code></td>
    <td class="tg-0pky"><code>int8_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky"><code>float</code></td>
    <td class="tg-0pky"><code>int32_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>float</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
</tbody>
</table>

## 约束说明

### groupList 约束
1. <strong>长度约束</strong>：<code>groupList</code> 的长度必须等于 <code>problemCount</code>。
2. <strong>数值范围约束</strong>：每个元素位于 <code>[0, k]</code>，并按升序排列。
3. <strong>累积和约束</strong>：<code>groupList</code> 的最后一个元素必须等于 <code>k</code>。

## 代码组织
```
├── 05_grouped_matmul_slice_k
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── grouped_matmul_slice_k.cpp # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 05_grouped_matmul_slice_k
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。切分信息由程序随机生成。
```
cd output/bin
./05_grouped_matmul_slice_k 128 512 1024 2048 0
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
