# DynamicOptimizedMatmul Example Readme

## 功能说明

- 算子功能：根据输入 shape 动态确定 Tiling 参数并自动选择最优 kernel 模板完成矩阵乘法，计算 \(C = A \times B\)。通过动态优化策略尽力获取最优性能。
- 计算公式：
  $$
    C_{m,n} = \sum_{k} A_{m,k} \times B_{k,n}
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
    <td class="tg-0pky"><code>layoutTagA</code></td>
    <td class="tg-0pky">矩阵 A 的排布标签</td>
    <td class="tg-0pky">0（RowMajor）| 1（ColumnMajor）</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>layoutTagB</code></td>
    <td class="tg-0pky">矩阵 B 的排布标签</td>
    <td class="tg-0pky">0（RowMajor）| 1（ColumnMajor）</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>deviceId</code></td>
    <td class="tg-0pky">NPU 卡 ID（默认 0）</td>
    <td class="tg-0pky">在设备的 NPU 有效范围内</td>
  </tr>
</tbody>
</table>

### 模板参数
<table class="tg" style="undefined;table-layout: fixed; width: 540px"><colgroup>
<col style="width: 130px">
<col style="width: 220px">
<col style="width: 190px">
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
    <td class="tg-0pky">矩阵 A 的数据类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementB</code></td>
    <td class="tg-0pky">矩阵 B 的数据类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementC</code></td>
    <td class="tg-0pky">输出矩阵的数据类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutA</code></td>
    <td class="tg-0pky">矩阵 A 的排布方式</td>
    <td class="tg-0pky"><code>layout::RowMajor</code> | <code>layout::ColumnMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutB</code></td>
    <td class="tg-0pky">矩阵 B 的排布方式</td>
    <td class="tg-0pky"><code>layout::RowMajor</code> | <code>layout::ColumnMajor</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutC</code></td>
    <td class="tg-0pky">输出矩阵的排布方式</td>
    <td class="tg-0pky"><code>layout::RowMajor</code></td>
  </tr>
</tbody>
</table>

## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementC|
|-|-|-|
|<code>fp16_t</code>|<code>fp16_t</code>|<code>fp16_t</code>|

### 工程说明
- 工程默认编译成静态库，如需编译成动态库，请将 CMakeLists.txt 中的 <code>STATIC</code> 改为 <code>SHARED</code>，并手动 export 动态库路径。
- 工程编译前会调用 Python 脚本生成代码，包括调用各模板的外围代码，以及 <code>launch_map.h</code>（包含 tilingKey 和具体 Kernel 的映射关系）。
- 如果需要进行批量性能测试，请注释掉精度比较代码，由于精度比较使用 CPU 算 golden，耗时较长。
- DynamicOptimizedMatmul 根据 shape 动态确定 Tiling 参数，并尽力选择最好的模板进行计算，尽力获取最优性能，但不保证是最优性能。

## 代码组织
```
examples/102_dynamic_optimized_matmul
├── CMakeLists.txt
├── README.md
├── dynamic_optimized_matmul.cpp
├── impl
│   ├── kernel
│   │   └── common_matmul_kernel.h
│   ├── scripts
│   │   ├── templates
│   │   │   ├── common_matmul_template.py
│   │   │   └── launch_map_template.py
│   │   ├── utils
│   │   │   └── config.py
│   │   └── wrapper_code_gen.py
│   └── wrapper # 自动生成
└── include
    ├── launch_map.h # 自动生成
    ├── do_tiling_b16.h
    ├── dynamic_optimized_matmul.h
    ├── platform_info.h
    ├── select_kernel_b16.h
    ├── tiling_params.h
    └── utils.h
```
## 工程说明
工程默认编译成静态库，如果想编译成动态库，请把CMakeLists.txt中的`STATIC`改为`SHARED`，并手动export动态库路径。
工程编译前会调用python脚本生成代码，具体包括调用各模板的外围代码，以及launch_map.h(包含tilingKey和具体Kernel的映射关系)
如果需要进行批量性能测试，请注释掉精度比较代码，由于精度比较使用cpu算golden，耗时较长。
DynamicOptimizedMatmul根据shape动态确定Tiling参数，并尽力选择最好的模板进行计算，尽力获取最优性能，但是不保证是最优性能。
## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)
- 执行算子
```
# 编译指定用例
bash scripts/build.sh 102_dynamic_optimized_matmul
cd output/bin
# 可执行文件名 |矩阵m轴|n轴|k轴|LayoutA|LayoutB|Device ID
# 0 is RowMajor, 1 is ColumnMajor
./102_dynamic_optimized_matmul 256 512 1024 0 1 0
```
执行结果如下，说明精度比对成功。
```
Compare success.
```