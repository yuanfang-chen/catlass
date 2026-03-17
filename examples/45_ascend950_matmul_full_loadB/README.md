# MatmulFullLoadB Example Readme
## 代码组织
```
├── 45_ascend950_matmul_full_loadB
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── matmul_full_loadB_tla.cpp # 主文件
```
## 功能介绍
- 该算子在43_ascend950_basic_matmul基础上支持B矩阵全载（需要一半的L1空间可以放入L1TileShape::N * problemShape.K），计算每个基本块时完整搬入B矩阵分块，而后pingpong搬入A矩阵；若L1空间不够B矩阵全载，则返回报错；
- B矩阵全载时，M轴越大，单核越能多次复用L1中的B矩阵、无需再从GM或L2Cache搬运B矩阵，性能收益就越大；
- B矩阵全载时，M轴较小，无法复用B矩阵，性能收益较43_ascend950_basic_matmul可能会出现劣化；
- 若problemShape.N <= L1TileShape::N，即N方向不切块分核，此时常用GemmIdentityBlockSwizzle策略即可适用；
- 若problemShape.N > L1TileShape::N，新增配套的GemmIdentityBlockSwizzleL1FullLoad<SwizzleOffset, SwizzleDirection, AicCoreNum>，使得每个核需要处理的基本块尽可能地连在一起，提升B矩阵分核全载时的块间复用率；
- 以32个cube核为例，常用的GemmIdentityBlockSwizzle策略，基本块分核顺序为0-1-2-...-30-31-0-1-2...-30-31-0-1-2...，每个核需要处理的基本块跳跃分布。新增的GemmIdentityBlockSwizzleL1FullLoad策略，基本块分核顺序为0-0..-0-1-1...-1-2-2...-31，每个核需要处理的基本块连续分布。

## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)，本用例为950算子，编译时需加-DCATLASS_ARCH=3510
- 执行算子
```
# 编译指定用例
bash scripts/build.sh 45_ascend950_matmul_full_loadB -DCATLASS_ARCH=3510
cd output/bin
# 可执行文件名 |矩阵m轴|n轴|k轴|Device ID
# Device ID可选，默认为0
./45_ascend950_matmul_full_loadB 256 512 256 0
```
执行结果如下，说明精度比对成功。
```
Compare success.
```
