---
name: catlass-example-to-aclnn
description: Guides converting a CATLASS example into an aclnn op using msOpGen. Use when the user asks to port a CATLASS example to aclnn, integrate with msOpGen, create an aclnn operator from catlass, or follow the basic_matmul_aclnn pattern.
---

# CATLASS 示例接入 aclnn

将 CATLASS 示例算子接入 aclnn 接口（msOpGen 工程），使算子可被 CANN 软件栈调用。参考示例：`examples/advanced/basic_matmul_aclnn`。

## 流程概览

1. 用 json 定义算子原型 → msOpGen 生成工程  
2. Host：实现 Tiling（及可选 InferShape/InferDataType）  
3. Device：实现 kernel，内部调用 CATLASS 模板，**从 tiling 取 M/N/K 等**  
4. op_kernel 工程中增加 CATLASS 头路径 → 编译、部署、调用  
## 0. 确认算子名称
参数为$ARGUMENTS[0]。去`examples`中找到`$ARGUMENTS[0]`，并确认该算子是否存在。
用户传入的参数可能为`$ARGUMENTS[0]`或`$EXAMPLE_ID_$ARGUMENTS[0]`，需要根据实际情况确认算子名称。
## 1. 生成基础工程
- 若根目录不存在`agent_generated`，则创建该目录。
- 在agent_generated目录下创建`$EXAMPLE_ID_$ARGUMENTS[0]_aclnn`目录。
- 确认用户的NPU型号。使用库上用例提供的json生成。
  ```bash
  msopgen gen -i <op>.json -c ai_core-<soc_version> -lan cpp -out <output_dir>
  ```

  `soc_version` 可用 `npu-smi info` 查看（如 `Ascendxxx`）。json 需 644、输出目录需 755。

## 2. Host：Tiling 与 TilingData

- 实现 `TilingFunc`：从 `context->GetInputShape/GetOutputShape` 取维度，校验合法后写入 tiling buffer。
- 定义 TilingData 与 kernel 约定一致（如 m、n、k），用 `BEGIN_TILING_DATA_DEF` / `TILING_DATA_FIELD_DEF` / `END_TILING_DATA_DEF`，并 `REGISTER_TILING_DATA_CLASS`。
- 需算子入图时，实现 `InferShape` 与 `InferDataType`。  
参考：`examples/advanced/basic_matmul_aclnn/op_host/`。

## 3. Device：Kernel 与 CATLASS

- Kernel 签名为 `(GM_ADDR self, GM_ADDR mat2, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)`，**不能**把 CATLASS 结构体（如 `GemmCoord`）作为 kernel 参数。
- 在 kernel 内：`GET_TILING_DATA(tiling_data, tiling)`，用 `tiling_data.m/n/k` 等构造 `Catlass::GemmCoord problemShape{...}`，再调用 CATLASS 模板（与对应 example 的 BlockMmad、MatmulKernel 等一致）。
- 参考：`examples/advanced/basic_matmul_aclnn/op_kernel/catlass_basic_matmul.cpp`。

## 4. 编译配置

- 在 **op_kernel** 的 `CMakeLists.txt` 中增加 CATLASS 头路径与架构：

  ```cmake
  add_ops_compile_options(ALL OPTIONS -I${CATLASS_INCLUDE_PATH} -DCATLASS_ARCH=2201)
  ```

  `${CATLASS_INCLUDE_PATH}` 指向 CATLASS 仓库的 `include` 目录。

## 5. 编译、部署与调用

- 按 CANN 文档完成 [算子工程编译](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha003/opdevg/Ascendcopdevg/atlas_ascendc_10_0068.html)、[算子包部署](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha003/opdevg/Ascendcopdevg/atlas_ascendc_10_0069.html)。
- 调用方需包含生成的 aclnn 头（如 `aclnn_catlass_basic_matmul.h`）并链接 `libcust_opapi.so`，通常位于 `$ASCEND_HOME_PATH/opp/vendors/customize/op_api/`。

## 本仓预置示例一键编译

```bash
bash scripts/build.sh basic_matmul_aclnn
# 安装算子包：cd output/run && chmod +x ./custom_opp_*.run && ./custom_opp_*.run
# 设置库路径后运行：output/bin/advanced/basic_matmul_aclnn 256 512 1024 [deviceId]
```

## 参考文件

| 角色 | 路径 |
|------|------|
| 算子原型 | `examples/advanced/basic_matmul_aclnn/catlass_basic_matmul.json` |
| Host 实现 | `examples/advanced/basic_matmul_aclnn/op_host/catlass_basic_matmul.cpp`、`catlass_basic_matmul_tiling.h` |
| Device 实现 | `examples/advanced/basic_matmul_aclnn/op_kernel/catlass_basic_matmul.cpp` |
| 调用示例 | `examples/advanced/basic_matmul_aclnn/basic_matmul_aclnn.cpp` |
| 详细说明 | `examples/advanced/basic_matmul_aclnn/README.md` |
