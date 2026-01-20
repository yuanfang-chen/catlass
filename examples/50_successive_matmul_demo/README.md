# Successive Matmul Demo Readme
## 功能说明
通过简单的实现A、B、C矩阵相乘，用于演示：
- fixpipe将l0c的结果搬移至l1
- 客户自定义custom名称空间用法
- 自定义copy的使用
说明：作为演示代码，在代码中增加了DumpTensor用于打印中间结果，以方使用者独立修改、调试代码。

## 流程说明
（1）A、B相乘
（2）结果通过fixpipe搬移到L1
（3）再与C相乘
（4）结果通过fixpipe搬移到gm
### fixpipe将l0c的结果搬移至l1
- 参见CopyL0CToL1函数：支持将l0c的结果搬移至l1

### 客户自定义custom名称空间用法
- Gemm::Tile、Gemm::Block、Gemm::Kernel名称空间为catlass库使用的名称空间
- 自定义的功能存到到Custom名称空间，比如：将新增的自定义Tile功能，放到Gemm::Tile::Custom名称空间
- 说明：由于C++模版偏特化限制，偏特化与模版类必须放在同一个名称空间下，否则偏特化会被识别为新的模版类，导致偏特化无法找到基础的模版类，故需要将基础模板类在Custom下重新实现一遍（客户直接Copy Catlass下的模版类实现）

### 自定义copy用法
- 客户可以根据自己的需求，自定义copy函数，比如：将l0c的结果搬移至l1时，客户可以自定义copy函数，将l0c的结果搬移至l1的指定地址
- 具体参见：successive_matmul_block_ab_c.hpp中CopyMm0OutFromL0CToL1A等copy的实现。

## 限制说明
- 为简化实现，聚焦核心功能，这里A、B、C的矩阵的m、n、k小于等于128。
## 代码组织
```
├── 50_successive_matmul_demo
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   ├── successive_matmul.cpp # 主文件: host侧kernel launcher
│   ├── successive_matmul_tiling.hpp # tiling文件
│   ├── successive_matmul_kernel.hpp # kernel文件
│   ├── successive_matmul_block_base.hpp # block文件
│   ├── successive_matmul_block_ab_c.hpp # block文件: 完成（a*b）*c
│   └── kernel_common.hpp # 公共头文件
```
## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)

### 脚本
```
clear

# 编译指定用例
function build() {
    rm -rf build
    rm -rf output
    bash scripts/build.sh --enable_ascendc_dump 50_successive_matmul_demo
}

# 执行算子
function run_kernel {
    cd output/bin/
    # ./50_successive_matmul_demo 128 128 128 128 12
    ./50_successive_matmul_demo 2 4 6 8 12
}

build
run_kernel
```
### 执行结果
```
Compare success.
```