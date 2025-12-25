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
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `problemCount` | 分组矩阵乘的组数 | - |
| `m` | 矩阵乘中左矩阵A的行 | - |
| `n` | 矩阵乘中右矩阵B的列 | - |
| `k` | 矩阵乘中左矩阵A的列（也即右矩阵的行数），各组k维度之和 | - |
| `deviceId` | 使用的NPU卡ID（默认0） | 在设备的NPU有效范围内 |


以下是GroupedMatmul所涉及的模板参数:

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 左矩阵的数据类型 | `int8_t` | ` fp16_t` | ` bfloat16_t` | ` float ` |
| `ElementB` | 右矩阵的数据类型 | `int8_t` | ` fp16_t` | ` bfloat16_t` | ` float ` |
| `ElementC` | 结果矩阵的数据类型 | `int32_t` | ` fp16_t` | ` float ` |
| `LayoutA` | 左矩阵的排布方式 | `layout::RowMajor` | ` layout::ColumnMajor` | ` layout::nZ ` | ` layout::zN ` |
| `LayoutB` | 右矩阵的排布方式 | `layout::RowMajor` | ` layout::ColumnMajor` | ` layout::nZ ` | ` layout::zN ` |
| `LayoutC` | 结果矩阵的排布方式 | `layout::RowMajor` |
| `groupList` | 分组k维度的累积列表，用于切分k维度 | 长度为`problemCount`的升序序列，每个元素在`[0, k]`范围内，最后一个元素等于`k` |

## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementC|
|-|-|-|
|`int8_t`|`int8_t`|`int32_t`|
|`fp16_t`|`fp16_t`|`fp16_t` / `bfloat16_t` / `float`|
|`bfloat16_t`|`bfloat16_t`|`fp16_t` / `bfloat16_t` / `float`|
|`float`|`float`|`fp16_t` / `bfloat16_t` / `float`|

### groupList约束

 <strong>groupList</strong>：
  - <strong>长度约束</strong>：<code>groupList</code> 的长度必须等于 <code>problemCount</code>。
  - <strong>数值范围约束</strong>：每个元素位于 <code>[0, k]</code>，并按升序排列。
  - <strong>累积和约束</strong>：<code>groupList</code> 是 k 轴切分的累积列表，最后一个元素必须等于 <code>k</code>。第 i 组的 k 维范围是从 <code>groupList[i-1]</code>（第一组为 0）到 <code>groupList[i]</code>。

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
