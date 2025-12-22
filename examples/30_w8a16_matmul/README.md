# W8A16Matmul Example Readme

## 功能说明

- 算子功能：对权重 B 进行 int8 反量化（per-tensor），转换为 FP16 后与 FP16 的 A 做矩阵乘，输出 FP16。
- 计算公式：
  $$
    B' = (B_{\text{int8}} + \text{deqZeroPoint}) \times \text{deqScalar},\quad
    C_{m,n} = \sum_{k} A_{m,k} \times B'_{k,n}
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
<table class="tg" style="undefined;table-layout: fixed; width: 620px"><colgroup>
<col style="width: 130px">
<col style="width: 240px">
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
    <td class="tg-0pky">矩阵 A 类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementPrologueB</code></td>
    <td class="tg-0pky">B 的量化存储类型</td>
    <td class="tg-0pky"><code>int8_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky">反量化后 B 的计算类型</td>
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
    <td class="tg-0pky"><code>layout::RowMajor</code> | <code>layout::ColumnMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutPrologueB</code></td>
    <td class="tg-0pky">B 的量化数据排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutB</code></td>
    <td class="tg-0pky">反量化后 B 排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code> | <code>layout::ColumnMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutC</code></td>
    <td class="tg-0pky">输出排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
</tbody>
</table>

参数类型映射表:

<table class="tg" style="undefined;table-layout: fixed; width: 560px"><colgroup>
<col style="width: 200px">
<col style="width: 160px">
<col style="width: 200px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">模板参数</th>
    <th class="tg-0pky">场景</th>
    <th class="tg-0pky">类型取值</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0pky"><code>ElementPrologueB</code></td>
    <td class="tg-0pky">量化输入</td>
    <td class="tg-0pky"><code>int8_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementA</code>/<code>ElementB</code>/<code>ElementC</code></td>
    <td class="tg-0pky">反量化 + 计算</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
</tbody>
</table>

## 约束说明

- 当前实现仅支持 RowMajor/ColumnMajor 排布；权重输入必须为 int8 量化格式，反量化参数固定为 <code>deqScalar=1.5</code>、<code>deqZeroPoint=0.1</code>（如需修改需调整源码）。
- 反量化采用 per-tensor（单尺度）模式；若输入为 ColumnMajor，会自动选择更优 tile 形状以保证性能。

## 代码组织
```
├── 30_w8a16_matmul
│   ├── CMakeLists.txt     # CMake 编译文件
│   ├── README.md
│   └── w8a16_matmul.cpp   # 主程序
```

## 使用示例
1. 编译样例代码。
```
bash scripts/build.sh 30_w8a16_matmul
```

2. 运行算子。
```
cd output/bin
./30_w8a16_matmul 256 512 1024 0
```
• 256：矩阵 m 轴  
• 512：矩阵 n 轴  
• 1024：矩阵 k 轴  
• 0：Device ID（可选，默认 0）

执行结果如下，说明样例执行成功。
```
Compare success.
```
