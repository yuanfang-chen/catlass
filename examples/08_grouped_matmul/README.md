# GroupedMatmul Example Readme

## 功能说明

 - 算子功能：完成分组矩阵乘计算（切k场景）
 - 计算公式：
 $$
   C_i = A_i \times B_i \quad (i = 0, 1, ..., problemCount-1)
 $$
  其中$A_i$和$B_i$是第$i$组的输入矩阵，$C_i$是第$i$组算子计算输出。各组矩阵的k维度不同，通过切k的方式实现分组计算。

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
    <td class="tg-0pky">分组矩阵乘的组数</td>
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
    <td class="tg-0pky">矩阵乘中左矩阵A的列（也即右矩阵的行数），各组k维度之和</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>deviceId</code></td>
    <td class="tg-0pky">使用的NPU卡ID（默认0）</td>
    <td class="tg-0pky">在设备的NPU有效范围内</td>
  </tr>  

</tbody>
</table>


以下是GroupedMatmul所涉及的模板参数:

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
    <td class="tg-0pky">左矩阵的数据类型</td>
    <td class="tg-0pky"><code>int8_t</code> | <code> fp16_t</code> | <code> bfloat16_t</code> | <code> float </code> </td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky">右矩阵的数据类型</td>
    <td class="tg-0pky"><code>int8_t</code> | <code> fp16_t</code> | <code> bfloat16_t</code> | <code> float </code> </td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky">结果矩阵的数据类型</td>
    <td class="tg-0pky"><code>int32_t</code> | <code> fp16_t</code> | <code> float </code> </td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutA</code></td>
    <td class="tg-0pky">左矩阵的排布方式</td>
    <td class="tg-0pky"><code>layout::RowMajor</code> | <code> layout::ColumnMajor</code> | <code> layout::nZ </code> | <code> layout::zN </code> </td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutB</code></td>
    <td class="tg-0pky">右矩阵的排布方式</td>
    <td class="tg-0pky"><code>layout::RowMajor</code> | <code> layout::ColumnMajor</code> | <code> layout::nZ </code> | <code> layout::zN </code> </td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutC</code></td>
    <td class="tg-0pky">结果矩阵的排布方式</td>
    <td class="tg-0pky"><code>layout::RowMajor</code> </td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>groupList</code></td>
    <td class="tg-0pky">分组k维度的累积列表，用于切分k维度</td>
    <td class="tg-0pky">长度为<code>problemCount</code>的升序序列，每个元素在<code>[0, k]</code>范围内，最后一个元素等于<code>k</code></td>
  </tr>  

</tbody>
</table>
参数类型映射表:

<table class="tg" style="undefined;table-layout: fixed; width: 1000px"><colgroup>
<col style="width: 100px">
<col style="width: 100px">
<col style="width: 100px">
<col style="width: 100px">
<col style="width: 100px">
<col style="width: 100px">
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
    <td class="tg-0pky"><code> float </code> </td>
    <td class="tg-0pky"><code> int8_t </code> </td>
    <td class="tg-0pky"><code> fp16_t </code> </td>
    <td class="tg-0pky"><code> fp16_t </code> </td>
    <td class="tg-0pky"><code> bfloat16_t </code> </td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky"><code> float </code> </td>
    <td class="tg-0pky"><code> int8_t </code> </td>
    <td class="tg-0pky"><code> fp16_t </code> </td>
    <td class="tg-0pky"><code> fp16_t </code> </td>
    <td class="tg-0pky"><code> bfloat16_t </code> </td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky"><code> float </code> </td>
    <td class="tg-0pky"><code> int32_t </code> </td>
    <td class="tg-0pky"><code> fp16_t </code> </td>
    <td class="tg-0pky"><code> float </code> </td>
    <td class="tg-0pky"><code> bfloat16_t </code> </td>
  </tr>
</tbody>
</table>


## 约束说明

### groupList约束

1. **长度约束**：
   - `groupList` 的长度必须等于 `problemCount`

2. **数值范围约束**：
   - `groupList` 中的每个元素必须在 `[0, k]` 范围内
   - `groupList` 必须是一个升序序列（即 `groupList[i] <= groupList[i+1]`）

3. **累积和约束**：
   - `groupList` 的最后一个元素必须等于 `k`（各组k维度之和）
   - 第i组的k维度为：`currentK = (i == 0) ? groupList[0] : (groupList[i] - groupList[i-1])`

## 代码组织
```
├── 08_grouped_matmul
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── grouped_matmul.cpp # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 08_grouped_matmul
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。测试样例数据随机生成，尺寸从命令行输入。
```
cd output/bin
./08_grouped_matmul 128 512 1024 2048 0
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
