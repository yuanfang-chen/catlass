# CATLASS 进阶实践

本文档按照由浅入深的次序，组织CATLASS模板库中的进阶材料，读者可按照个人兴趣查阅具体内容。

- [CATLASS算子开发初体验（视频）](https://www.bilibili.com/video/BV1DmBhBNEu8/?spm_id_from=333.1387.collection.video_card.click&vd_source=ae7f2ef56954c6e4a7397c8386a66b47)：`昇腾CANN`推出的【码力全开特辑】CATLASS学习系列课程第二讲。以基础Matmul算子为例，完整介绍基于NPU的矩阵乘理论建模、代码实现（host/kernel/block三个层面）。

- TLA（Tensor Layout Abstraction）介绍：
    - [Layout数据结构](./02_advanced_collections/tla/01_layout.md)：提供了多维坐标与内存的映射关系。
    - [Tensor](./02_advanced_collections/tla/02_tensor.md)：抽象了数组元素在内存中的组织方式与存储方式的细节，包含4个模板参数: `BuiltinTensor`、 `Layout`、 `Coord`、 `Position`。
    - TLA使用背景与开发指南（待完善）

- [Swizzle](./02_advanced_collections/swizzle_explanation.md) - 介绍模板库的`Swizzle`策略，即AI Core对基本任务块的分配关系和计算顺序。

- [dispatch_policies](./02_advanced_collections/dispatch_policies.md) - 对模板库在`Block`层面上`BlockMmad`中的一个重要模板参数`DispatchPolicy`的介绍。

- [catlass_optimize_guidance](./02_advanced_collections/catlass_optimize_guidance.md)：矩阵乘快速调优指引，包括如何通过应用不同的Dispatch策略、Tiling调参、Swizzle调参方式，快速获得性能提升。

- [matmul_template_summary](./02_advanced_collections/matmul_template_summary.md)：对模板库的`examples`目录内已有的`matmul`模板设计进行介绍，包含样例模板清单、理论模板清单、工程优化清单、模板应用浅述，可用于matmul性能调优时参考。