# W4A8GroupedMatmulMSD Example Readme

## 功能说明

- 算子场景：分组矩阵乘，输入和权重均为 4bit 量化表示，结合多尺度（per-group & per-token）反量化系数恢复精度。
- 计算流程概述：
  1. 根据 <code>groupList</code> 将输入按 M 轴切分为 <code>g</code> 个子问题。
  2. 将激活/权重 int4 解码为 int8，再乘以融合的 per-group & per-channel scale，以及 per-token scale。
  3. 完成每组矩阵乘并累加 bias，输出按组拼接。

## 参数说明

### 运行参数
（目前目录仅包含数据生成脚本，待接入算子入口时可复用同名参数。）

| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `g` | 分组数 | - |
| `kGroupSize` | 每组 K 分片大小 | `k % kGroupSize == 0` |
| `m` | 激活行数（全组总和） | - |
| `n` | 权重列数 | 需为偶数，NZ 打包建议满足 64 对齐 |
| `k` | 激活列数/权重行数 | 需为偶数，NZ 打包建议满足 16 对齐 |

### 模板参数
（根据数据格式推导的期望模板定义，实际算子可按需调整）

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 激活解码后类型 | `int8_t`（由 int4 解码） |
| `ElementB` | 权重解码后类型 | `int8_t`（由 int4 解码） |
| `ElementC` | 输出/累加类型 | `fp16_t` 或 `float` |
| `LayoutA` | 激活排布 | `layout::nZ` |
| `LayoutB` | 权重排布 | `layout::nZ` |
| `LayoutC` | 输出排布 | `layout::RowMajor` |

参数类型映射表:

| 模板参数 | 场景 | 类型取值 |
| --- | --- | --- |
| `ElementA`/`ElementB` | 量化输入 | `int8_t`（由 int4 解码） |
| `ElementC` | 输出 | `fp16_t` 或 `float` |

## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementC|
|-|-|-|
|`int8_t`|`int8_t`|`fp16_t`|

- 不支持转置（<code>transA</code>、<code>transB</code> 必须为 0）。
- <code>k</code> 与 <code>n</code> 需为偶数；<code>k % kGroupSize == 0</code>；建议 <code>k</code> 能被 16 整除、<code>n</code> 能被 64 整除以满足 NZ 打包。
- <code>groupList</code> 长度为 <code>g</code>、升序，最后一个元素等于 <code>m</code>。

## 代码组织
```
├── 35_w4a8_grouped_matmul_msd
│   ├── gen_data.py   # 数据与标杆生成
│   └── README.md
```

## 使用示例
当前目录仅提供数据生成脚本，可根据生成的数据接入对应算子实现。

1. 生成测试数据（在样例目录执行）。
```
python3 gen_data.py 4 64 256 128 512
```
• 4：分组数 g  
• 64：kGroupSize  
• 256：m 轴  
• 128：n 轴  
• 512：k 轴  

生成的 <code>data</code> 目录包含 <code>inputA.dat</code>、<code>inputB.dat</code>、<code>inputBias.dat</code>、<code>inputScale.dat</code>、<code>inputPerTokenScale.dat</code> 及 <code>expected.dat</code> 等文件，可用于算子校验。
