# GroupGemm Example Readme

## 功能说明

- 算子功能：在一次调用中处理多组矩阵乘需求，依次求解 \(C_i = A_i \times B_i\)。
- 计算公式：
  $$
    C_i = A_i \times B_i \quad (i = 0, 1, ..., \text{groupCount}-1)
  $$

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
    <td class="tg-0pky"><code>groupCount</code></td>
    <td class="tg-0pky">分组数量</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>mList</code></td>
    <td class="tg-0pky">各组矩阵A的行数列表</td>
    <td class="tg-0pky">逗号分隔的<code>groupCount</code>个正整数</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>nList</code></td>
    <td class="tg-0pky">各组矩阵B的列数列表</td>
    <td class="tg-0pky">逗号分隔的<code>groupCount</code>个正整数</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>kList</code></td>
    <td class="tg-0pky">各组矩阵A的列数（也即矩阵B的行数）列表</td>
    <td class="tg-0pky">逗号分隔的<code>groupCount</code>个正整数</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>deviceId</code></td>
    <td class="tg-0pky">使用的NPU卡ID（默认0）</td>
    <td class="tg-0pky">在设备的NPU有效范围内</td>
  </tr>
</tbody>
</table>

以下是GroupGemm所涉及的模板参数:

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
    <td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code> | <code>float</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky">矩阵B的数据类型</td>
    <td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code> | <code>float</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky">输出矩阵及累积的数据类型</td>
    <td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code> | <code>float</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementBias</code></td>
    <td class="tg-0pky">偏置与中间向量的数据类型</td>
    <td class="tg-0pky"><code>fp16_t</code> | <code>bfloat16_t</code> | <code>float</code></td>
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
    <td class="tg-0pky"><code>float</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky"><code>float</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky"><code>float</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementBias</code></td>
    <td class="tg-0pky"><code>float</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
    <td class="tg-0pky"><code>fp16_t</code></td>
    <td class="tg-0pky"><code>bfloat16_t</code></td>
  </tr>
</tbody>
</table>

## 约束说明

1. <strong>列表长度</strong>：<code>mList</code>、<code>nList</code>、<code>kList</code> 长度均需等于 <code>groupCount</code>。
2. <strong>对齐与 workspace</strong>：内部使用 <code>256</code> 字节对齐为 A/B 准备 workspace，需预留足够显存。

## 代码组织
```
├── 16_group_gemm
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── group_gemm.cpp     # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 16_group_gemm
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序（列表使用逗号分隔）。
```
cd output/bin
./16_group_gemm 2 128,256 256,128 512,768 0
```
• 2：分组数量（groupCount）

• 128,256：各组 m 轴

• 256,128：各组 n 轴

• 512,768：各组 k 轴

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
