# CATLASS 算子模板库学习清单

---
> 本文整理了当前CATLASS算子相关的学习资料（包括仓内文档以及昇腾社区相关材料），按照基础指引、进阶学习、调测实践、API清单四个层面进行梳理归档，并提供了Ascend C算子开发方相关材料指路，方便开发者根据自身学习阶段和实际需求快速获取需要的知识总结。

[TOC]

## 00 AscendC算子开发
>使用和深度开发CATLASS算子需要具备Ascend C算子开发基础，推荐在初步了解Ascend C后再开始学习CATLASS。

- [昇腾社区在线课程](https://www.hiascend.com/edu/courses)：通过体系化的课程视频学习昇腾。相关课程推荐：
    - [Ascend C算子开发（入门）](https://www.hiascend.com/developer/courses/detail/1691696509765107713)
    - [Ascend C算子开发（进阶）](https://www.hiascend.com/developer/courses/detail/1696414606799486977)
    - [Ascend C算子开发（高级）](https://www.hiascend.com/developer/courses/detail/1696690858236694530)

- [Ascend C算子开发文档](https://www.hiascend.com/document/detail/zh/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_map_10_0002.html)

## 01 基础指引

>在这一节，我们关注CATLASS整体情况的介绍，以及基于模板拼装实现example层次算子开发体验。

- [一站式掌握CATLASS模板库基本概念（视频）](https://www.bilibili.com/video/BV1f1BDBMES2/?spm_id_from=333.1387.collection.video_card.click&vd_source=ae7f2ef56954c6e4a7397c8386a66b47)：`昇腾CANN`推出的【码力全开特辑】CATLASS学习系列课程第一讲。完整介绍CATLASS整体情况、算子快速上手、发展全景、生态共建。

- [快速上手](./01_basic_tutorials/quickstart.md)：介绍环境准备、和模板库提供的算子样例的编译执行。

- [项目目录](./01_basic_tutorials/dir_structure.md)：介绍CATLASS仓目录结构。

- [matmul基础实践](./01_basic_tutorials/dev_guide.md)：以基础Matmul算子为例，介绍基于模板拼装的算子开发过程，助力开发者实现模板库使用从0到1的实践。

- [matmul调优实践](./01_basic_tutorials/tutorials.md)：以三类Matmul算子`BasicMatmul`、`SplitKMatmul`、`GroupMatmul`为例，介绍模板拼装、编译执行、性能测试、tiling调优等更进阶体验，助力开发者实现模板库使用从1到N的实践。

## 02 进阶学习
>在这一节，我们将从理论和代码两个方面深入介绍CATLASS，从理论建模、代码实现两个方案学习CATLASS算子开发。

- [CATLASS算子开发初体验（视频）](https://www.bilibili.com/video/BV1DmBhBNEu8/?spm_id_from=333.1387.collection.video_card.click&vd_source=ae7f2ef56954c6e4a7397c8386a66b47)：`昇腾CANN`推出的【码力全开特辑】CATLASS学习系列课程第二讲。以基础Matmul算子为例，完整介绍基于NPU的矩阵乘理论建模、代码实现（host/kernel/block三个层面）。

- TLA（Tensor Layout Abstraction）介绍：
    - [Layout数据结构](./02_advanced_collections/tla/01_layout.md)：提供了多维坐标与内存的映射关系。
    - [Tensor](./02_advanced_collections/tla/02_tensor.md)：抽象了数组元素在内存中的组织方式与存储方式的细节，包含4个模板参数: `BuiltinTensor`、 `Layout`、 `Coord`、 `Position`。
    - TLA使用背景与开发指南（待完善）

- [Swizzle](./02_advanced_collections/swizzle_explanation.md) - 介绍模板库的`Swizzle`策略，即AI Core对基本任务块的分配关系和计算顺序。

- [dispatch_policies](./02_advanced_collections/dispatch_policies.md) - 对模板库在`Block`层面上`BlockMmad`中的一个重要模板参数`DispatchPolicy`的介绍。

- [catlass_optimize_guidance](./02_advanced_collections/catlass_optimize_guidance.md)：矩阵乘快速调优指引，包括如何通过应用不同的Dispatch策略、Tiling调参、Swizzle调参方式，快速获得性能提升。

- [matmul_template_summary](./02_advanced_collections/matmul_template_summary.md)：对模板库的`examples`目录内已有的`matmul`模板设计进行介绍，包含样例模板清单、理论模板清单、工程优化清单、模板应用浅述，可用于matmul性能调优时参考。

- [样例设计文档](./02_advanced_collections/example_design_collections.md)：汇总当前一些样例的设计思路并做代码拆解。

- 样例开发上库流程指引（待完善）：包含算子原型设计、交付件编写、pr提出、pr运行CI、检视合入。

## 03 调测实践

- [调测工具清单](./03_evaluation/evaluation_collections.md)：使用[CANN](https://www.hiascend.com/cann)已有的工具进行调测、调优的开发实践。包含[msDebug](./tools/msdebug.md)、[printf](./tools/print.md)、[ascendc_dump](./tools/ascendc_dump.md)、[msProf&Profiling](./tools/performance_tools.md)、[msTuner_CATLASS](../../tools/tuner/README.md)。

- 调测案例（待完善）
    
## 04 API清单

- [api_quick_start](./04_api_list/api_quick_start.md)：介绍CATLASS的分层特征与通用矩阵乘法GEMM API。

- [API清单入口](./04_api_list/README.md)