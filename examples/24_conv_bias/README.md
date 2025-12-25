# ConvBias Example Readme

## 功能说明

- 算子功能：实现 3D 卷积并在输出上直接叠加偏置。
- 计算公式：假定输入 \(\text{input}\) 的形状为 \((N, C_{in}, D_i, H_i, W_i)\)，卷积核 \(\text{weight}\) 的形状为 \((C_{out}, C_{in}, K_d, K_h, K_w)\)，输出 \(\text{output}\) 的形状为 \((N, C_{out}, D_o, H_o, W_o)\)。
  $$
    \text{output}(n, c_{out}) = \text{bias}(c_{out}) + \sum_{c=0}^{C_{in}-1} \text{weight}(c_{out}, c) \star \text{input}(n, c)
  $$
  其中 \(\star\) 为互相关运算，输出尺寸为：
  $$
  \begin{aligned}
    D_o &= \left\lfloor\frac{D_i + 2 \cdot padding[0] - dilation[0] \cdot (K_d - 1) - 1}{stride[0]}\right\rfloor + 1 \\
    H_o &= \left\lfloor\frac{H_i + 2 \cdot padding[1] - dilation[1] \cdot (K_h - 1) - 1}{stride[1]}\right\rfloor + 1 \\
    W_o &= \left\lfloor\frac{W_i + 2 \cdot padding[2] - dilation[2] \cdot (K_w - 1) - 1}{stride[2]}\right\rfloor + 1
  \end{aligned}
  $$

## 参数说明

### 运行参数
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `batch` | 批大小 | - |
| `di` | 输入深度 | - |
| `cin1` | 输入通道分块数（`ceilDiv(cin, 16)`） | - |
| `hi` | 输入高度 | - |
| `wi` | 输入宽度 | - |
| `cin0` | 输入通道分块大小（通常为 16） | - |
| `cout` | 输出通道数 | - |
| `kd`/`kh`/`kw` | 卷积核深度/高度/宽度 | - |
| `sD`/`sH`/`sW` | 深度/高度/宽度方向步长 | - |
| `dD`/`dH`/`dW` | 深度/高度/宽度方向 dilation | - |
| `pD`/`pH`/`pW` | 深度/高度/宽度方向 padding | - |
| `deviceId` | 使用的 NPU 卡 ID（默认 0） | 在设备的 NPU 有效范围内 |

### 模板参数
| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementFmap` | 输入特征图数据类型 | `fp16_t` |
| `ElementFilter` | 卷积核数据类型 | `fp16_t` |
| `ElementBias` | 偏置数据类型 | `fp16_t` |
| `ElementOut` | 输出数据类型 | `fp16_t` |
| `LayoutFmap` | 输入特征图排布 | `layout::NDC1HWC0` |
| `LayoutFilter` | 卷积核排布 | `layout::KDC1KHKWN1N0C0` |
| `LayoutOut` | 输出排布 | `layout::NDC1HWC0` |
| `LayoutBias` | 偏置排布 | `layout::VectorLayout` |

参数类型映射表:

| 模板参数 | 场景 | 类型取值 |
| --- | --- | --- |
| `ElementFmap` | 默认 | `fp16_t` |
| `ElementFilter` | 默认 | `fp16_t` |
| `ElementBias` | 默认 | `fp16_t` |
| `ElementOut` | 默认 | `fp16_t` |

## 约束说明
### 参数类型映射表:
|ElementFmap|ElementFilter|ElementBias|ElementOut|
|-|-|-|-|
|`fp16_t`|`fp16_t`|`fp16_t`|`fp16_t`|

- 本实现采用 W 轴全载、单分支的基础 Conv3D，要求 <code>weightL1Size + inputL1Size + biasL1Size &lt; ArchTag::L1_SIZE</code>，其中：
  - <code>weightL1Size = kh × kw × 512</code>
  - <code>hoInL1Max = 16 / W_o + 2</code>
  - <code>hiInL1Max = min(H_i, (hoInL1Max - 1) × stride[1] + 1 + (kh - 1) × dilation[1])</code>
  - <code>inputL1Size = hiInL1Max × W_i × 32</code>
  - <code>biasL1Size = 64</code>
- 运行时输入 shape 需与 <code>gen_data.py</code> 生成数据保持一致。

## 代码组织
```
├── 24_conv_bias
│   ├── CMakeLists.txt   # CMake 编译文件
│   ├── README.md
│   ├── gen_data.py      # 输入/标杆数据生成
│   └── conv_bias.cpp    # 主程序
```

## 使用示例
1. 生成测试数据。
```
python3 examples/24_conv_bias/gen_data.py 32 64 1 32 48 128 1 1 1 1 1 1 1 1 1 0 0 0 float16
```
• 32/64/1/32/48/128：依次为 batch、cin、di、hi、wi、cout  
• 1 1 1：kd、kh、kw  
• 1 1 1：stride  
• 1 1 1：dilation  
• 0 0 0：padding  
• float16：数据类型

2. 编译样例并生成可执行文件。
```
bash scripts/build.sh 24_conv_bias
```

3. 运行算子。
```
cd output/bin
./24_conv_bias 32 1 4 32 48 16 128 1 1 1 1 1 1 1 1 1 0 0 0 0
```

执行结果如下，说明样例执行成功。
```
Compare success.
```
