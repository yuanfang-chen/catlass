# GroupedMatmulSliceMDequantMoeCombine Example Readme
## 代码组织
```
├── 501_grouped_matmul_slice_m_dequant_moe_combine
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── grouped_matmul_slice_m_dequant_moe_combine.cpp # 主文件
```
## 功能介绍
- 该算子支持A矩阵在m轴切分，和B矩阵按照group分组进行矩阵乘。之后进行per token的量化、和基于tokenRanks做moe combine，最后和residual做累加。
- A/B矩阵为int8类型，channelScale、tokenScale、logits为fp32，输入residual为bf16，groupList、tokenRanks为int64，输出结果为fp32。
## 使用示例
因为GroupedMatmul参数较多，所以该示例直接在代码中承载输出参数`groupList`、`tokenRanks`、`channelScale`、`tokenScale`、`logits`。

- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)
- 执行算子
```
# 编译指定用例
bash scripts/build.sh 501_grouped_matmul_slice_m_dequant_moe_combine
# cd [代码仓路径]/output/bin
# 可执行文件名|group数量|最后token数|矩阵m轴|n轴|k轴|Device ID
# Device ID可选，默认为0
./501_grouped_matmul_slice_m_dequant_moe_combine 128 128 512 1024 2048 0
```
执行结果如下，说明精度比对成功。
```
Compare success.
```