# GroupedMatmulSliceM Example Readme
## 代码组织
```
├── 62_ascend950_fp8_epilogue_quant_matmul
│   ├── CMakeLists.txt             # CMake编译文件
|   ├── run_test.py        
│   ├── fp8_epilogue_quant_matmul.cpp # 主文件
│   └── README.md
```
## 功能介绍
该算子支持A矩阵和B矩阵进行矩阵乘。之后进行pergroup、per token、per channel的量化操作。
## 使用示例
相关输入配置具体详见[fp8_epilogue_quant_matmul.cpp](fp8_epilogue_quant_matmul.cpp)。
如果需要输入grouplist配置(例如通过tensorList方式构造输入)，可以参考python_extension中相应实现
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)
- 编译指定用例
bash scripts/build.sh -DCATLASS_BISHENG_ARCH=3510 62_ascend950_fp8_epilogue_quant_matmul
- 接下来，执行`run_test.py`，生成测试用例，并且调用上一步编译的用例进行计算，输出比较的结果。 

以下是一个完整示例
当前transa,transb 只支持0, n k 只支持偶数
```
bash scripts/build.sh 62_ascend950_fp8_epilogue_quant_matmul -DCATLASS_ARCH=3510 

python3 examples/62_ascend950_fp8_epilogue_quant_matmul/run_test.py --csv examples/62_ascend950_fp8_epilogue_quant_matmul/test_cases_example.csv --dtype float --output output.csv

python3 examples/62_ascend950_fp8_epilogue_quant_matmul/run_test.py m k n transa transb deviceid--dtype float 

```

执行结果如下，说明精度比对成功。
```
✓ 测试通过!
```