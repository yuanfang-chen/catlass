# DynamicOptimizedQuantMatmulPerTokenBasic Example Readme
## 代码组织

```shell
├── CMakeLists.txt
├── README.md
├── dynamic_optimized_quant_matmul_per_token_basic.cpp
├── impl
│   ├── kernel
│   │   ├── padding_per_token_matmul_kernel.h
│   ├── scripts
│   │   ├── templates
│   │   │   ├── padding_per_token_matmul_template.py
│   │   ├── utils
│   │   │   └── config.py
│   │   └── wrapper_code_gen.py
│   └── wrapper # 自动生成
│       ├── padding_per_token_matmul_kernel_int8_t_layout00_padding000.cpp # 自动生成
│       ├── padding_per_token_matmul_kernel_int8_t_layout01_padding000.cpp # 自动生成
│       ├── padding_per_token_matmul_kernel_int8_t_layout10_padding000.cpp # 自动生成
│       ├── padding_per_token_matmul_kernel_int8_t_layout11_padding000.cpp # 自动生成
└── include
    ├── do_tiling_b16.h
    ├── dynamic_optimized_matmul.h
    ├── launch_map.h # 自动生成
    ├── platform_info.h
    ├── select_kernel_b16.h
    ├── tiling_params.h
    └── utils.h
```

## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)
- 执行算子
```
# 编译指定用例
bash scripts/build.sh 103_dynamic_optimized_quant_matmul_per_token_basic
cd output/bin
# 可执行文件名 |矩阵m轴|n轴|k轴|LayoutA|LayoutB|Device ID
# 0 is RowMajor, 1 is ColumnMajor
./103_dynamic_optimized_quant_matmul_per_token_basic 256 512 1024 0 1 0
```
执行结果如下，说明精度比对成功。
```
Compare success.
```

如果需要进行批量性能测试，请注释掉精度比较代码，由于精度比较使用CPU计算golden，耗时较长。
