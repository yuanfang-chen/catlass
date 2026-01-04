# Mla_Preprocess Example Readme
## 代码组织
```
├── 500_mla_preprocess
│   ├── CMakeLists.txt # CMake编译文件
│   ├── gen_data.py
│   ├── mla_preprocess.cpp 
│   └── README.md
```
## 功能介绍
- TODO 待补充
## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)   

- 接下来，先执行`gen_data.py`，生成测试样例，测试用例需要从命令行输入, 执行该命令后会在当前路径下生成data目录，包含算子的输入数据和用于精度验证的golden数据。   
- 然后执行算子，这里要注意的是执行算子的输入shape和上面第一步生成数据的shape一致。

以下是一个完整的shell脚本示例
```
b=8
s=16
he=7168
# headNum取值范围：32
headNum=32
blockNum=192
# blockSize取值范围：128
blockSize=128

# 0:CACHE_MODE_PA_BSND 双入双出
# 1:CACHE_MODE_PA_NZ 高性能cache（双入双出、NZ存储）
cacheMode=1

dtype=float16         # float16/bfloat16
weightDkvKrDqFormat=0 # 0:nd 1:nz
weightUqQrFormat=0    # 0:nd 1:nz
weightUkFormat=0      # 0:nd 1:nz
rmsnorm_epsilon_cq=0.000001
rmsnorm_epsilon_ckv=0.000001
device=0

function build() {
    rm -rf build
    rm -rf output
    bash ../../scripts/build.sh 500_mla_preprocess
}

function gen_data() {
    python3 gen_data.py $b $s $he $headNum $blockNum $blockSize $cacheMode $dtype $weightDkvKrDqFormat $weightUqQrFormat $weightUkFormat --epsilon_cq $rmsnorm_epsilon_cq --epsilon_ckv $rmsnorm_epsilon_ckv
    echo "Data gen finished"
}

function run_kernel {
    echo 'Case: b=' $b ' s=' $s ' he=' $he ' headNum=' $headNum ' blockNum=' $blockNum ' blockSize=' $blockSize ' cacheMode=' $cacheMode ' dtype=' $dtype ' weightDkvKrDqFormat=' $weightDkvKrDqFormat ' weightUqQrFormat=' $weightUqQrFormat ' weightUkFormat=' $weightUkFormat ' rmsnorm_epsilon_cq=' $rmsnorm_epsilon_cq ' rmsnorm_epsilon_ckv=' $rmsnorm_epsilon_ckv ' device=' $device
    cd ../../output/bin/
    ./500_mla_preprocess $b $s $he $headNum $blockNum $blockSize $cacheMode $dtype $weightDkvKrDqFormat $weightUqQrFormat $weightUkFormat --epsilon_cq $rmsnorm_epsilon_cq --epsilon_ckv $rmsnorm_epsilon_ckv --device $device
}

build
gen_data
run_kernel
```

执行结果如下，说明精度比对成功。
```
Compare success.
```