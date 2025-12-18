# GroupedMatmulA4W4 Example Readme
## 代码组织
```
├── 51_grouped_matmul_a4w4
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── grouped_matmul_a4w4.cpp # 主文件
```
## 功能介绍
该算子支持A矩阵在m轴切分，和B矩阵按照group分组进行矩阵乘。之后进行per token的量化操作。
A/B矩阵为int4类型，scale为uint64，perTokenScale为float，输出结果为bf16/fp16
## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)
- 执行算子
```
# 编译指定用例
bash scripts/build.sh 51_grouped_matmul_a4w4
cd output/bin
# 可执行文件名|group数量|矩阵m轴|n轴|k轴|Device ID
# Device ID可选，默认为0
./51_grouped_matmul_a4w4 128 512 1024 2048 0
```
执行结果如下，说明精度比对成功。
```
Compare success.
```