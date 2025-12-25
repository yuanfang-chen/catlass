# BasicConv2d Example Readme

## 功能说明

- 算子功能：实现带填充、步长和 dilation 的二维卷积。
- 计算公式：输入 \(\text{input}\) 形状为 \((N, C_{in}, H_i, W_i)\)，卷积核 \(\text{weight}\) 形状为 \((C_{out}, C_{in}, K_h, K_w)\)，输出 \(\text{output}\) 形状为 \((N, C_{out}, H_o, W_o)\)。
  $$
    \text{output}(n, c_{out}) = \sum_{c=0}^{C_{in}-1} \text{weight}(c_{out}, c) \star \text{input}(n, c)
  $$
  其中 \(\star\) 为互相关运算，输出尺寸为：
  $$
  \begin{aligned}
    H_o &= \left\lfloor\frac{H_i + padTop + padBottom - dilation_h \times (K_h - 1) - 1}{stride_h}\right\rfloor + 1 \\
    W_o &= \left\lfloor\frac{W_i + padLeft + padRight - dilation_w \times (K_w - 1) - 1}{stride_w}\right\rfloor + 1
  \end{aligned}
  $$

## 参数说明

### 运行参数
<table class="tg" style="undefined;table-layout: fixed; width: 740px"><colgroup>
<col style="width: 140px">
<col style="width: 320px">
<col style="width: 280px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0pky">参数名</th>
    <th class="tg-0pky">描述</th>
    <th class="tg-0pky">约束</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0pky"><code>batch</code></td>
    <td class="tg-0pky">批大小</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>hi</code></td>
    <td class="tg-0pky">输入高度</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>wi</code></td>
    <td class="tg-0pky">输入宽度</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>cin</code></td>
    <td class="tg-0pky">输入通道数</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>cout</code></td>
    <td class="tg-0pky">输出通道数</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>kh</code>/<code>kw</code></td>
    <td class="tg-0pky">卷积核高度/宽度</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>padLeft</code>/<code>padRight</code>/<code>padTop</code>/<code>padBottom</code></td>
    <td class="tg-0pky">左右/上下 padding</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>strideH</code>/<code>strideW</code></td>
    <td class="tg-0pky">高度/宽度方向步长</td>
    <td class="tg-0pky">-</td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>dilationH</code>/<code>dilationW</code></td>
    <td class="tg-0pky">高度/宽度方向 dilation</td>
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
<col style="width: 230px">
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
    <td class="tg-0pky"><code>ElementFmap</code></td>
    <td class="tg-0pky">输入特征图类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementFilter</code></td>
    <td class="tg-0pky">卷积核类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>ElementOut</code></td>
    <td class="tg-0pky">输出类型</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutFmap</code></td>
    <td class="tg-0pky">输入排布</td>
    <td class="tg-0pky"><code>layout::NC1HWC0</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutFilter</code></td>
    <td class="tg-0pky">卷积核排布</td>
    <td class="tg-0pky"><code>layout::CI1KHKWCOCI0</code></td>
  </tr>
  <tr>
    <td class="tg-0pky"><code>LayoutOut</code></td>
    <td class="tg-0pky">输出排布</td>
    <td class="tg-0pky"><code>layout::NC1HWC0</code></td>
  </tr>
</tbody>
</table>

参数类型映射表:

<table class="tg" style="undefined;table-layout: fixed; width: 520px"><colgroup>
<col style="width: 180px">
<col style="width: 140px">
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
    <td class="tg-0pky"><code>ElementFmap</code>/<code>ElementFilter</code>/<code>ElementOut</code></td>
    <td class="tg-0pky">默认</td>
    <td class="tg-0pky"><code>fp16_t</code></td>
  </tr>
</tbody>
</table>

## 约束说明

### 参数类型映射表:
|ElementFmap|ElementFilter|ElementOut|
|-|-|-|-|
|<code>fp16_t</code>|<code>fp16_t</code>|<code>fp16_t</code>|

## 代码组织
```
├── 33_basic_conv2d
│   ├── CMakeLists.txt   # CMake 编译文件
│   ├── README.md
│   └── basic_conv2d.cpp # 主程序
```

## 使用示例
1. 编译样例代码。
```
bash scripts/build.sh 33_basic_conv2d
```

2. 运行算子（以下示例对应 hi=33、wi=43、kh=3、kw=3 等默认形状）。
```
cd output/bin
./33_basic_conv2d 2 33 43 112 80 3 3 2 2 2 2 2 2 1 1 0
```
• 参数依次为 batch、hi、wi、cin、cout、kh、kw、padLeft、padRight、padTop、padBottom、strideH、strideW、dilationH、dilationW、deviceId  

执行结果如下，说明样例执行成功。
```
Compare success.
```
