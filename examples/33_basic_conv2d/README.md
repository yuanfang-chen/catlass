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
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `batch` | 批大小 | - |
| `hi` | 输入高度 | - |
| `wi` | 输入宽度 | - |
| `cin` | 输入通道数 | - |
| `cout` | 输出通道数 | - |
| `kh`/`kw` | 卷积核高度/宽度 | - |
| `padLeft`/`padRight`/`padTop`/`padBottom` | 左右/上下 padding | - |
| `strideH`/`strideW` | 高度/宽度方向步长 | - |
| `dilationH`/`dilationW` | 高度/宽度方向 dilation | - |
| `deviceId` | NPU 卡 ID（默认 0） | 在设备的 NPU 有效范围内 |

### 模板参数
| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementFmap` | 输入特征图类型 | `fp16_t` |
| `ElementFilter` | 卷积核类型 | `fp16_t` |
| `ElementOut` | 输出类型 | `fp16_t` |
| `LayoutFmap` | 输入排布 | `layout::NC1HWC0` |
| `LayoutFilter` | 卷积核排布 | `layout::CI1KHKWCOCI0` |
| `LayoutOut` | 输出排布 | `layout::NC1HWC0` |

参数类型映射表:

| 模板参数 | 场景 | 类型取值 |
| --- | --- | --- |
| `ElementFmap`/`ElementFilter`/`ElementOut` | 默认 | `fp16_t` |

## 约束说明

### 参数类型映射表:
|ElementFmap|ElementFilter|ElementOut|
|-|-|-|-|
|`fp16_t`|`fp16_t`|`fp16_t`|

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
