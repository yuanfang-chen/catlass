# MatmulAdd Example Readme

## 功能说明

- 算子功能：完成矩阵乘法并进行逐元素加法，计算 \(D = A \times B + X\)。
- 计算公式：
  $$
    D_{m,n} = \sum_{k} A_{m,k} \times B_{k,n} + X_{m,n}
  $$
  其中 <code>X</code> 与输出矩阵 <code>D</code> 在形状与排布上保持一致。

## 参数说明

以下是本样例的运行参数：
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `m` | 矩阵A的行数 | - |
| `n` | 矩阵B的列数 | - |
| `k` | 矩阵A的列数（同时为矩阵B的行数） | - |
| `deviceId` | 使用的NPU卡ID（默认0） | 在设备的NPU有效范围内 |

以下是MatmulAdd所涉及的模板参数:

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 矩阵A的数据类型 | `int8_t` | `fp16_t` | `bfloat16_t` | `float` |
| `ElementB` | 矩阵B的数据类型 | `int8_t` | `fp16_t` | `bfloat16_t` | `float` |
| `ElementC` | 中间累积与输出的数据类型 | `int32_t` | `fp16_t` | `float` |
| `ElementX` | 加法输入X的数据类型 | `int32_t` | `fp16_t` | `float` |
| `LayoutA` | 矩阵A的排布方式 | `layout::RowMajor` | `layout::ColumnMajor` |
| `LayoutB` | 矩阵B的排布方式 | `layout::RowMajor` | `layout::ColumnMajor` |
| `LayoutC` | 输出矩阵及加数X的排布方式 | `layout::RowMajor` |


## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementC|
|-|-|-|
|`int8_t`|`int8_t`|`int32_t`|
|`fp16_t`|`fp16_t`|`fp16_t` / `bfloat16_t` / `float`|
|`bfloat16_t`|`bfloat16_t`|`fp16_t` / `bfloat16_t` / `float`|
|`float`|`float`|`fp16_t` / `bfloat16_t` / `float`|

## 代码组织
```
├── 03_matmul_add
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── matmul_add.cpp     # 主文件
```

## 使用示例
1. 编译样例代码，并编译生成相应的算子可执行文件。
```
bash scripts/build.sh 03_matmul_add
```

2. 切换到可执行文件的编译目录`output/bin`下，执行算子样例程序。测试样例数据随机生成。
```
cd output/bin
./03_matmul_add 128 512 1024 0
```
• 128：矩阵m轴

• 512：n轴

• 1024：k轴

• 0：Device ID，可选，默认为0

执行结果如下，说明样例执行成功。
```
Compare success.
```
