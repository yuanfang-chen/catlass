# BatchedMatmul Example Readme

## 功能说明

- 算子功能：对一批矩阵执行批量矩阵乘法，计算每个批次的 \(C_i = A_i \times B_i\)。
- 计算公式：
  $$
    C_i = A_i \times B_i \quad (i = 0, 1, ..., \text{problemCount}-1)
  $$
  其中 \(A_i\) 和 \(B_i\) 均支持按批次独立存储，输出 \(C_i\) 保持与输入批次一致。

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
    <td class="tg-0pky">批次数量（每个批次一组矩阵乘）</td>
    <td class="tg-0pky">大于0的整数</td>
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
    <td class="tg-0pky">矩阵A的列数（同时为矩阵B的行数）</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>deviceId</code></td>
    <td class="tg-0pky">使用的NPU卡ID（默认0）</td>
    <td class="tg-0pky">在设备的NPU有效范围内</td>
  </tr>
</tbody>
</table>

以下是BatchedMatmul所涉及的模板参数:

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
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky">矩阵B的数据类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky">输出矩阵的数据类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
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
</tbody>
</table>

参数类型映射表:

<table class="tg" style="undefined;table-layout: fixed; width: 600px"><colgroup>
<col style="width: 150px">
<col style="width: 150px">
<col style="width: 150px">
<col style="width: 150px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">模板参数</th>
    <th class="tg-0pky">默认场景</th>
    <th class="tg-0pky">可选场景1</th>
    <th class="tg-0pky">可选场景2</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0pky"><code>ElementA</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutA</code></td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
    <td class="tg-0pky"><code>layout::ColumnMajor</code></td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutB</code></td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
    <td class="tg-0pky"><code>layout::ColumnMajor</code></td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutC</code></td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
  </tr>
</tbody>
</table>

## 约束说明

无。

## 代码组织
```
├── 01_batched_matmul
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── batched_matmul.cpp # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 01_batched_matmul
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。批次数和矩阵尺寸从命令行输入。
```
cd output/bin
./01_batched_matmul 5 256 512 1024 0
```
• 5：批次数（problemCount）

• 256：矩阵m轴

• 512：n轴

• 1024：k轴

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
