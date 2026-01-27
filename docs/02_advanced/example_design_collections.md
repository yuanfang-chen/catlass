# CATLASS 样例设计文档

本文档汇总当前一些样例的设计思路和代码拆解，读者可按照个人兴趣查阅具体内容。

- [10_grouped_matmul_slice_m_per_token_dequant](./example_design/10_grouped_matmul_slice_m_per_token_dequant.md) - 拆解模板库的样例10，包含原型设计、样例实现、example组装、kernel实现方案。对希望了解“groupMatmul+后处理”类型的算子实现有指导价值。
- [34_single_splitk_matmul](./example_design/34_single_splitk_matmul.md) - 拆解模板库的样例34“单核切K矩阵乘”算子，包含样例实现、example组装、AIC/AIV计算流程、算法设计等。
- [matmul泛化工程简介](../../examples/102_dynamic_optimized_matmul/README.md) - 样例102为Matmul的动态优化工程，针对泛化场景根据理论建模选择适合的高性能矩阵乘模板，样例文档中包含了非常多的矩阵乘设计方案可供学习：
    - [工程结构介绍](../../examples/102_dynamic_optimized_matmul/doc/工程结构介绍.md)
    - [CommonMatmul设计文档](../../examples/102_dynamic_optimized_matmul/doc/CommonMatmul.md)