# MatmulAdd Example Readme

## 功能说明

- 算子功能：完成矩阵乘法并进行逐元素加法，计算 \(D = A \times B + X\)。
- 计算公式：
  $$
    D_{m,n} = \sum_{k} A_{m,k} \times B_{k,n} + X_{m,n}
  $$
  其中 <code>X</code> 与输出矩阵 <code>D</code> 在形状与排布上保持一致。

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

以下是MatmulAdd所涉及的模板参数:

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
    <td class="tg-0pky">中间累积与输出的数据类型</td>
    <td class="tg-0pky"><code>int32_t</code> | <code>fp16_t</code> | <code>float</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementX</code></td>
    <td class="tg-0pky">加法输入X的数据类型</td>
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
    <td class="tg-0pky">输出矩阵及加数X的排布方式</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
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
  <tr>
    <td class="tg-0pky"><code>ElementX</code></td>
    <td class="tg-0pky"><code>float</code></td>
    <td class="tg-0pky"><code>int32_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>float</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
</tbody>
</table>

## 约束说明

无。

## 代码组织
```
├── 03_matmul_add
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── matmul_add.cpp     # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 03_matmul_add
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。测试样例数据随机生成。
```
cd output/bin
./03_matmul_add 128 512 1024 0
```
• 128：矩阵m轴

• 512：n轴

• 1024：k轴

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
