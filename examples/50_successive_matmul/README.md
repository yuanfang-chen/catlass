# Fixpipe进行随路quant的 Example Readme
## 功能说明
- example里面用A、B矩阵相乘得到结果，再将结果使用fixpipe搬移到gm，以演示fixpipe的随路搬移功能
- 将A、B的矩阵的m、n、k小于等于128，以简化实现。
## 代码组织
```
├── 33_successive_matmul
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   ├── successive_matmul.cpp # 主文件
│   ├── successive_matmul_tiling.cpp # tiling文件
│   ├── successive_matmul_kernel.cpp # kernel文件
│   ├── successive_matmul_block.hpp # block文件
│   └── kernel_common.hpp # 公共头文件
```
## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)
- 执行算子
```
# 编译指定用例
bash scripts/build.sh 33_successive_matmul
# cd [代码仓路径]/output/bin
# 可执行文件名 |矩阵m轴|n轴|k轴|Device ID
# Device ID可选，默认为0,
./33_successive_matmul 128 128 128 0
```
执行结果如下，说明精度比对成功。
```
Compare success.
```