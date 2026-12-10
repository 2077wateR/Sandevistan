# Sandevistan 架构图 · Architecture atlas

[English home](../README.md) · [中文首页](../README_ZH.md) · [API](api.md) · [Benchmarks / 实测](benchmarks.md)

这些图对应 [v1.9 预览源码](https://github.com/2077wateR/Sandevistan/tree/1b90101b6357afa04da173f46db67461d40d889d)。五张图覆盖数据输入、编译和执行、Ray 双卡部署、参数网格流转及代码依赖。双卡拓扑画的是此次单节点实测环境，多节点运行需要各 Actor 访问同一套面板。

<a id="architecture-en"></a>
These diagrams describe the [v1.9 preview source](https://github.com/2077wateR/Sandevistan/tree/1b90101b6357afa04da173f46db67461d40d889d). The five views cover data inputs, compilation and execution, a single-node Ray deployment, the grid-search lifecycle, and module dependencies. A multi-node deployment needs paths accessible to every actor. The overview is available in both languages. The detailed diagrams retain the Chinese labels from the original atlas and have English captions below.

| 图 / View | 关注点 / Main question |
| --- | --- |
| [系统总览 / System overview](#overview) | 输入如何到达三类研究输出？ / How do inputs produce the three kinds of output? |
| [分层架构 / Engine layers](#layers) | API、编译器、运行时如何分工？ / Where do the API, compiler, and runtime responsibilities sit? |
| [部署拓扑 / Deployment](#deployment) | Driver、Actor 与 GPU 怎么连接？ / How do the driver, actors, and GPUs connect? |
| [网格搜索 / Grid search](#grid-search) | 参数块何时派发、计算并归并？ / When are chunks assigned, computed, and merged? |
| [模块依赖 / Module dependencies](#dependencies) | 核心调用关系从哪里读起？ / Which modules own the key calls? |

<a id="overview"></a>
## 系统总览 · System overview

![Architecture overview from inputs, through execution planning, to factor values, IC metrics, and portfolio backtests](assets/architecture-overview-en.svg)

[中文版总览](assets/architecture-overview.svg)。`partition.py` 划分表达式，`codegen.py` 生成融合内核，`runtime.py` 执行计划。 / The partitioner splits expression graphs, code generation produces fused kernels, and the runtime executes the plan.

<a id="layers"></a>
## 分层架构 · Engine layers

![Layered engine showing API entry points, expression semantics, compiler, runtime, and GPU kernels](assets/architecture-layers.svg)

公开 API、表达式和 GPU 内核由编译与运行时连接。 / The public API and the expression layer feed the compiler. The runtime executes the resulting phases using the generated and specialized GPU kernels. [Partitioner](../sandevistan/partition.py) · [Runtime](../sandevistan/runtime.py)

<a id="deployment"></a>
## 部署拓扑 · Deployment

![One Ray driver coordinates two GPU actors and shared panel files on a single host](assets/architecture-deployment.svg)

单节点双卡运行中，每个 GPU Actor 绑定一张卡，读取共享或本地可见的面板路径。 / In this measured single-node setup, the driver assigns work to one actor per GPU. Workers read locally accessible or shared panel paths. [Ray integration](../sandevistan/cluster.py)

<a id="grid-search"></a>
## 网格搜索 · Grid search

![Grid search swimlane with Cartesian parameter axes, driver scheduling, actor micro-batches, and ordered summaries](assets/architecture-grid-search.svg)

Driver 将参数轴映射为任务块，Actor 在本卡用微批计算，摘要按输入参数顺序归并。 / The driver maps parameter axes to chunks, actors evaluate micro-batches on their own GPUs, and the driver assembles summaries in the original axis order. [Scheduling](https://github.com/2077wateR/Sandevistan/blob/1b90101b6357afa04da173f46db67461d40d889d/sandevistan/_cluster_schedule.py) · [Dispatch and results](../sandevistan/cluster.py)

<a id="dependencies"></a>
## 模块依赖 · Module dependencies

![Module dependency graph connecting the public API, IO, scheduling, graph partitioning, kernel generation and evaluation](assets/architecture-dependencies.svg)

`cluster.py` 连接数据与运行时，`runtime.py` 调用图切分和 GPU 执行路径。 / The cluster layer coordinates input panels and runtime execution. The runtime uses compiled graph stages and specialized evaluation kernels. [Cluster](../sandevistan/cluster.py) · [Runtime](../sandevistan/runtime.py)
