# A2Fp8E4M3Matmul Example Readme

## 功能说明

- 算子功能：演示 FP8 E4M3（软实现）输入的矩阵乘，先将 FP8 数据伪量化为 FP16，再完成 GEMM 并输出 FP16。
- 计算公式：
  $$
    C_{m,n} = \sum_{k} A_{m,k} \times B_{k,n}
  $$
  其中 A、B 为 FP8（E4M3）格式存储，经伪量化后参与计算。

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
<col style="width: 140px">
<col style="width: 220px">
<col style="width: 260px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">模板参数</th>
    <th class="tg-0pky">描述</th>
    <th class="tg-0pky">有效范围</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0pky"><code>ElementPrologueA</code></td>
    <td class="tg-0pky">A 的输入（FP8 存储）类型</td>
    <td class="tg-0pky"><code>int8_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementPrologueB</code></td>
    <td class="tg-0pky">B 的输入（FP8 存储）类型</td>
    <td class="tg-0pky"><code>int8_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementA</code></td>
    <td class="tg-0pky">伪量化后 A 的计算类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky">伪量化后 B 的计算类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky">累加类型</td>
    <td class="tg-0pky"><code>float</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutPrologueA</code></td>
    <td class="tg-0pky">A 的输入排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutPrologueB</code></td>
    <td class="tg-0pky">B 的输入排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutA</code></td>
    <td class="tg-0pky">计算时 A 的排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutB</code></td>
    <td class="tg-0pky">计算时 B 的排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutC</code></td>
    <td class="tg-0pky">输出排布</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
</tbody>
</table>

参数类型映射表:

<table class="tg" style="undefined;table-layout: fixed; width: 640px"><colgroup>
<col style="width: 180px">
<col style="width: 180px">
<col style="width: 280px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">模板参数</th>
    <th class="tg-0pky">场景</th>
    <th class="tg-0pky">类型取值</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0pky"><code>ElementPrologueA</code>/<code>ElementPrologueB</code></td>
    <td class="tg-0pky">FP8 输入</td>
    <td class="tg-0pky"><code>int8_t</code>（E4M3 编码）</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementA</code>/<code>ElementB</code></td>
    <td class="tg-0pky">伪量化后</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky">累加</td>
    <td class="tg-0pky"><code>float</code></td>
  </tr>
</tbody>
</table>

## 约束说明

- 可执行文件仅支持 <code>trans_a</code>、<code>trans_b</code> 均为 0 的场景，如需转置需修改源码中对应布局。
- 输入数据需要通过 <code>gen_data.py</code> 生成，包含 <code>input/a_8.bin</code>、<code>input/b_8.bin</code> 以及 <code>output/expected_data.bin</code>。
- 算子内部固定使用 <code>mScalar=2</code>、<code>nScalar=2</code> 与 <code>splitkLength=1024</code> 进行分片。

## 代码组织
```
├── 29_a2_fp8_e4m3_matmul
│   ├── CMakeLists.txt   # CMake 编译文件
│   ├── README.md
│   ├── gen_data.py      # 数据生成脚本
│   └── fp8_matmul.cpp   # 主程序
```

## 使用示例
1. 生成测试数据（在样例目录执行，trans 参数用于生成不同布局的输入）。
```
python3 gen_data.py 256 512 1024 0 0
```
• 256：m 轴  
• 512：n 轴  
• 1024：k 轴  
• 0 / 0：trans_a、trans_b

2. 编译样例代码。
```
bash scripts/build.sh 29_a2_fp8_e4m3_matmul
```

3. 运行算子。
```
cd output/bin
./29_a2_fp8_e4m3_matmul 256 512 1024 0
```

执行结果如下，说明样例执行成功。
```
Compare success.
```
