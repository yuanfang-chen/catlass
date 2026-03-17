# GroupedMatmulSliceMFixpipeDequant Example Readme
## 代码组织
```
├── 56_ascend950_grouped_matmul_slice_m_fixpipe_dequant
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── grouped_matmul_slice_m_fixpipe_dequant.cpp # 主文件
```
## 功能介绍
该算子支持A矩阵在m轴切分，然后和B矩阵按照group分组进行矩阵乘。之后进行per_tensor或per_channel的fixpipe随路反量化操作。

A/B矩阵为int8类型，scale为float，输出结果为half。

## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)，本用例为950算子，编译时需加-DCATLASS_ARCH=3510
- 执行算子
```
# 编译指定用例
bash scripts/build.sh 56_ascend950_grouped_matmul_slice_m_fixpipe_dequant -DCATLASS_BISHENG_ARCH=3510
cd output/bin
# 可执行文件名|group数量|矩阵m轴|n轴|k轴|量化模式|Device ID
# 量化模式可选0或1，0表示per_tensor，1表示per_channel
# Device ID可选，默认为0
./56_ascend950_grouped_matmul_slice_m_fixpipe_dequant 128 512 1024 2048 0 0
```
执行结果如下，说明精度比对成功。
```
Compare success.
```

## 使用说明
GroupedMatmulSliceMFixpipeDequant默认使用的DispatchPolicy MmadDequant支持以下几个模板参数：

|模板参数|默认值|参数说明|
|---------|-----------------|-----------------|
|ArchTag| 无 | 指定架构型号 | 
|enableUnitFlag| false | 是否开启Unitflag，开启L0C多缓冲时必须设置为false |
|useHF32| false | 是否开启HF32，仅float类型支持 |
|l0CStages| 1 | 指定L0C的缓冲区数量，设置为2即可开启L0C双缓冲|
|enableL1Resident| false | 是否开启L1常驻 |
|l1AStages | 2 | L1上加载矩阵A的Buffer数量 |
|l1BStages | 2 | L1上加载矩阵B的Buffer数量 |
|l0AStages | 2 | L0上加载矩阵A的Buffer数量 |
|l0AStages | 2 | L0上加载矩阵B的Buffer数量 |

设矩阵Shape为`M N K`, L1上的分块大小为`m1 n1 k1`，M方向的分块数量`mTiles = CeilDiv(M, m1)`，N方向的分块数量`nTiles = CeilDiv(N, n1)`，总任务数为`taskBlocks = mTiles * nTiles`，在以下两种情况下可以选择开启enableL1Resident：

1.`mTies = 1`，且`nTiles > CoreNum`，且`K < 2 * k1`。此时还可以设置`l0CStages=2`(需要关闭enableUnitFlag)，如果空间不足无法设置`l0CStages=2`，则将`n1`设置为原来的一半。

2.`nTies = 1`，且`mTiles > CoreNum`, 且`K < 2 * k1`。此时还可以设置`l0CStages=2`(需要关闭enableUnitFlag)，如果空间不足无法设置`l0CStages=2`，则将`m1`设置为原来的一半。