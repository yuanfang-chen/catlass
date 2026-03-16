# GroupedMatmulSliceMPerTokenDequantTla Example Readme
## 代码组织
```
├── 47_ascend950_grouped_matmul_slice_m_per_token_dequant
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── grouped_matmul_slice_m_per_token_dequant_tla.cpp # 主文件
```
## 功能介绍
该算子支持A矩阵在m轴切分，和B矩阵按照group分组进行矩阵乘。之后进行per token和per channel的量化操作。
A/B矩阵为int8类型，scale为bf16/half/fp32，pertokenScale为bf16/half/fp32，输出结果为half/fp32

## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)
- 执行算子
```
# 编译指定用例
bash scripts/build.sh 47_ascend950_grouped_matmul_slice_m_per_token_dequant
cd output/bin
# 可执行文件名|group数量|矩阵m轴|n轴|k轴|Device ID
# Device ID可选，默认为0
./grouped_matmul_slice_m_per_token_dequant_tla 128 512 1024 2048 0
```
执行结果如下，说明精度比对成功。
```
Compare success.
```
## 原型设计
|名称/Name|类型/Class|数据类型/Dtype|维度/Dims|格式/Format|描述/Description|
|---|---|---|---|---|---|
|matA|inTensor|int8|[m, k]|ND|左矩阵|
|matB|inTensor|int8|[groupCount, n, k]|ND|右矩阵，支持转置|
|groupList|inTensor|int|[groupCount]|ND|m轴方向分组大小，累加和列表|
|scale|inTensor|bf16/fp16/fp32|[groupCount, n]|ND|perChannel量化系数|
|perToken|inTensor|bf16/fp16/fp32|[m]|ND|perToken量化系数|
|matD|outTensor|bf16/fp16/fp32|[m, n]|ND|输出矩阵|