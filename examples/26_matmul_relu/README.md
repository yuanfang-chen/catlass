# MatmulRelu Example Readme

## 功能说明

- 算子功能：完成矩阵乘并对结果应用 ReLU 激活，计算 \(D = \mathrm{ReLU}(A \times B)\)。
- 计算公式：
  $$
    D_{m,n} = \max\left(0,\; \sum_{k} A_{m,k} \times B_{k,n}\right)
  $$

## 参数说明

### 运行参数
<table class="tg" style="undefined;table-layout: fixed; width: 520px"><colgroup>
<col style="width: 120px">
<col style="width: 220px">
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
    <td class="tg-0pky"><code>m</code></td>
    <td class="tg-0pky">矩阵 A 的行数</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>n</code></td>
    <td class="tg-0pky">矩阵 B 的列数</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>k</code></td>
    <td class="tg-0pky">矩阵 A 的列数（矩阵 B 的行数）</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>deviceId</code></td>
    <td class="tg-0pky">NPU 卡 ID（默认 0）</td>
    <td class="tg-0pky">在设备的 NPU 有效范围内</td>
  </tr>
</tbody>
</table>

### 模板参数
<table class="tg" style="undefined;table-layout: fixed; width: 560px"><colgroup>
<col style="width: 130px">
<col style="width: 220px">
<col style="width: 210px">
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
    <td class="tg-0pky">矩阵 A 类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky">矩阵 B 类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky">输出矩阵类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutA</code></td>
    <td class="tg-0pky">矩阵 A 排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code> | <code>layout::ColumnMajor</code> | <code>layout::zN</code> | <code>layout::nZ</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutB</code></td>
    <td class="tg-0pky">矩阵 B 排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code> | <code>layout::ColumnMajor</code> | <code>layout::zN</code> | <code>layout::nZ</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutC</code></td>
    <td class="tg-0pky">输出矩阵排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
</tbody>
</table>

参数类型映射表:

<table class="tg" style="undefined;table-layout: fixed; width: 420px"><colgroup>
<col style="width: 170px">
<col style="width: 110px">
<col style="width: 140px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">模板参数</th>
    <th class="tg-0pky">场景</th>
    <th class="tg-0pky">类型取值</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0pky"><code>ElementA</code>/<code>ElementB</code>/<code>ElementC</code></td>
    <td class="tg-0pky">默认</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
</tbody>
</table>

## 约束说明

- 当 <code>LayoutA</code> 或 <code>LayoutB</code> 为 <code>layout::RowMajor</code>/<code>layout::ColumnMajor</code> 时，会按 512 字节对齐（块状 Padding）将输入搬入 L1，以满足硬件对齐要求；<code>layout::zN</code>/<code>layout::nZ</code> 不进行额外 Padding。
- 若 <code>LayoutA</code> 与 <code>LayoutB</code> 同为 <code>layout::ColumnMajor</code>，算子自动选择更优的 tile 形状（<code>L1TileShape=256×128×256</code>）以提升性能。

## 代码组织
```
├── 26_matmul_relu
│   ├── CMakeLists.txt   # CMake 编译文件
│   ├── README.md
│   └── matmul_relu.cpp  # 主程序
```

## 使用示例
1. 编译样例代码。
```
bash scripts/build.sh 26_matmul_relu
```

2. 运行算子。
```
cd output/bin
./26_matmul_relu 256 512 1024 0
```
• 256：矩阵 m 轴  
• 512：矩阵 n 轴  
• 1024：矩阵 k 轴  
• 0：Device ID（可选，默认 0）

执行结果如下，说明样例执行成功。
```
Compare success.
```
