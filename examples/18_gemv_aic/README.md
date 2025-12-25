# GemvAic Example Readme

## 功能说明

- 算子功能：执行矩阵-向量乘（AIC 路径），计算 \(y = A \times x\)。
- 计算公式：
  $$
    y_m = \sum_{n} A_{m,n} \times x_n
  $$

## 参数说明

以下是本样例的运行参数：
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `m` | 矩阵A的行数 | - |
| `n` | 矩阵A的列数（同时为向量x长度） | - |
| `deviceId` | 使用的NPU卡ID（默认0） | 在设备的NPU有效范围内 |

以下是GemvAic所涉及的模板参数:

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 矩阵A的数据类型 | `float` |
| `ElementX` | 输入向量x的数据类型 | `float` |
| `ElementC` | 中间累积的数据类型 | `float` |
| `ElementY` | 输出向量y的数据类型 | `float` |
| `LayoutA` | 矩阵A的排布方式 | `layout::RowMajor` |
| `LayoutX` | 向量x的排布方式 | `layout::VectorLayout` |
| `LayoutY` | 输出向量y的排布方式 | `layout::VectorLayout` |

## 约束说明

### 参数类型映射表:
|ElementA|ElementX|ElementY|
|-|-|-|
|`float`|`float`|`float`|

## 代码组织
```
├── 18_gemv_aic
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── gemv_aic.cpp       # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 18_gemv_aic
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。
```
cd output/bin
./18_gemv_aic 256 512 0
```
• 256：矩阵m轴

• 512：n轴（向量 x 长度）

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
