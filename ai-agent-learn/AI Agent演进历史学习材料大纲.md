# 《AI Agent：从提示词到智能体工程》学习大纲

## 前言：如何理解 AI Agent 的演进

### 1. 为什么不能只画一条演进路线
### 2. 能力演进：生成 → 检索 → 工具 → 多步行动 → 长任务
### 3. 工程演进：Prompt → Context / State → Agent Harness / Loop → Graph → Harness Engineering / Evaluation
### 4. 生态协议演进：Function Calling → 插件/API → MCP → Gateway
### 5. 三层阅读结构：主线、进阶、参考
### 6. MCP 三级深度：初级、中级、高级
### 7. 新术语、成熟术语与作者归纳标签
### 8. Harness 与 Loop 的依赖关系


## 阅读路线索引

### 主线层：按顺序学习
- 第1—14章
- 第18—25章
- 第29—30章
- 第35—36章
- 第41章、第47章、第51章
- 第57—62章

### 进阶层：按问题选读
- 第15—18章：MCP 中级与高级
- 第26—28章：Harness 执行与 MCP 管理
- 第31—46章：高级 Loop、Graph、Multi-Agent 与 Harness Engineering
- 第48—56章：评估、安全与生产化
- 第63—66章：工程实践

### 参考层：需要时查询
- 附录 A—T：术语、框架、检查清单、MCP 版本与历史时间线

# 第一篇：Agent 出现之前——从确定性程序到大语言模型

## 第1章 传统软件如何完成任务

### 1.1 输入、规则与输出
### 1.2 确定性程序的优势
### 1.3 传统工作流与状态机
### 1.4 规则系统面对开放任务的局限
### 1.5 为什么自然语言任务难以被完全编码

## 第2章 大语言模型带来的变化

### 2.1 从规则执行到概率生成
### 2.2 大语言模型的基本交互方式
### 2.3 In-Context Learning
### 2.4 模型能力与模型行为的不稳定性
### 2.5 单次调用能够解决的问题
### 2.6 单次调用无法解决的问题

## 第3章 早期 LLM Agent 浪潮

### 3.1 从 Chatbot 到最小 Agent
### 3.2 2023 年历史案例：ChatGPT Plugins、BabyAGI、AutoGPT
### 3.3 三类案例分别代表能力接入、任务队列与长循环自治
### 3.4 早期 Agent 暴露的可靠性问题

# 第二篇：Prompt Engineering——首先控制模型如何思考和回答

## 第4章 为什么出现提示词工程

### 4.1 同一个模型为什么会产生不同结果
### 4.2 自然语言指令的歧义
### 4.3 模型能力与任务表达之间的鸿沟
### 4.4 从“与模型聊天”到“设计模型输入”
### 4.5 提示词工程解决的问题
### 4.6 提示词工程不能解决的问题

## 第5章 提示词工程的核心结构

### 5.1 角色与目标
### 5.2 任务说明
### 5.3 背景信息
### 5.4 约束条件
### 5.5 示例
### 5.6 输出格式
### 5.7 验收标准
### 5.8 错误处理要求

## 第6章 提示词工程的主要模式

### 6.1 Zero-shot
### 6.2 Few-shot
### 6.3 思维分解
### 6.4 任务分步
### 6.5 结构化输出
### 6.6 自我检查
### 6.7 生成—批评—修改
### 6.8 Prompt Chaining
### 6.9 示例：同一任务的 Zero-shot 与 Few-shot 写法
### 6.10 示例：Prompt Chaining 的三阶段拆解

## 第7章 提示词工程的瓶颈

### 7.1 Prompt 越来越长
### 7.2 静态 Prompt 无法适应动态任务
### 7.3 模型缺少外部事实
### 7.4 模型无法直接执行行动
### 7.5 对话历史不断膨胀
### 7.6 指令、数据与工具说明相互干扰
### 7.7 从 Prompt Engineering 走向 Context Engineering

---

# 第三篇：Tool Use、RAG 与 MCP——让 Agent 连接外部世界

## 第8章 为什么模型需要工具

### 8.1 模型知识的时间边界
### 8.2 幻觉与事实可靠性
### 8.3 计算、搜索与数据访问
### 8.4 从生成文本到执行动作
### 8.5 Tool Calling 的基本机制
### 8.6 工具使用带来的新风险

## 第9章 Agent 工具系统

### 9.1 工具的名称与描述
### 9.2 参数 Schema
### 9.3 工具发现
### 9.4 工具选择
### 9.5 工具调用
### 9.6 工具结果回传
### 9.7 工具错误处理
### 9.8 工具权限与最小授权
### 9.9 工具设计也是提示词设计
### 9.10 示例：可被模型正确理解的工具 Schema

## 第10章 RAG 与外部知识

### 10.1 为什么不能把所有知识写进 Prompt
### 10.2 检索增强生成的基本流程
### 10.3 文档切分与索引
### 10.4 查询改写与召回
### 10.5 重排序
### 10.6 引用与事实核验
### 10.7 Agentic RAG
### 10.8 RAG 的局限
### 10.9 示例：一次 RAG 查询的检索与验证过程

## 第11章 为什么需要 MCP

### 11.1 工具接入的碎片化问题
### 11.2 私有插件协议的局限
### 11.3 Agent 与外部系统的多对多连接
### 11.4 工具能力的动态发现
### 11.5 上下文接入的标准化需求
### 11.6 MCP 要解决的问题
### 11.7 MCP 不负责解决的问题
### 11.8 MCP 与 Tool Calling 的区别
### 11.9 MCP 与 API 的区别
### 11.10 MCP 与传统插件系统的区别
### 11.11 示例：直接 API 与 MCP Server 的选择

## 第12章 MCP 的核心架构

### 12.1 Host—Client—Server 与信任边界
### 12.2 2026-07-28 请求自描述的无状态核心
### 12.3 可选 server/discover 与业务状态边界
### 12.4 2025-era 兼容与版本协商

## 第13章 MCP 的核心能力

### 13.1 Tools、Resources、Prompts
### 13.2 server/discover 与列表缓存提示
### 13.3 MRTR：input_required 与原请求重试
### 13.4 Tasks 扩展与弃用能力

## 第14章 从工具调用到真正的 Agent

### 14.1 Tool Calling 与 Agent Loop 的区别
### 14.2 ReAct 的研究来源
### 14.3 Think → Act → Observe 修复测试示例
### 14.4 验证、停止与无进展处理

## 第15章 MCP 中的控制权模型

### 15.1 模型、应用、用户与 Host 的职责
### 15.2 MRTR 请求不等于授权
### 15.3 现代与旧式控制模型对照

## 第16章 MCP 的连接与执行流程

### 16.1 2026 无握手调用流程
### 16.2 server/discover 可选预检
### 16.3 input_required—inputResponses 重试
### 16.4 2025-era 双栈兼容

## 第17章 MCP 的传输方式

### 17.1 STDIO
### 17.2 Legacy HTTP+SSE
### 17.3 Streamable HTTP 的替代原因
### 17.4 2026 无状态 HTTP、路由 Header 与迁移窗口
### 17.5 三代传输对照

## 第18章 MCP 与 Agent 能力生态

### 18.1 文件系统 MCP Server
### 18.2 数据库 MCP Server
### 18.3 搜索与浏览器 MCP Server
### 18.4 企业 SaaS MCP Server
### 18.5 开发工具 MCP Server
### 18.6 私有业务系统 MCP Server
### 18.7 MCP Server 组合
### 18.8 MCP Marketplace 与能力发现
### 18.9 MCP 如何降低集成成本
### 18.10 MCP 带来的新治理问题

## 第19章 为什么提示词工程演进为上下文工程

### 19.1 Prompt 只是 Context 的一部分
### 19.2 Agent 的输入为什么持续变化
### 19.3 上下文窗口是一种稀缺资源
### 19.4 信息不足与信息过载
### 19.5 错误上下文如何导致错误行动
### 19.6 上下文工程解决的问题
### 19.7 上下文工程与提示词工程的边界

## 第20章 Agent 上下文的组成

### 20.1 系统指令
### 20.2 用户任务
### 20.3 对话历史
### 20.4 工具定义
### 20.5 工具执行结果
### 20.6 外部知识
### 20.7 工作区状态
### 20.8 用户与环境信息
### 20.9 中间计划与任务状态
### 20.10 验收标准与安全策略
### 20.11 MCP Resources
### 20.12 MCP Resource Templates
### 20.13 MCP Prompts 与 Tool Results
### 20.14 多 MCP Server 的上下文聚合
### 20.15 外部上下文的可信度与来源标记

## 第21章 上下文工程的核心操作

### 21.1 Write：写入外部状态
### 21.2 Select：选择相关信息
### 21.3 Compress：压缩历史信息
### 21.4 Isolate：隔离任务上下文
### 21.5 Retrieve：按需检索
### 21.6 Inject：动态注入
### 21.7 Evict：淘汰无关信息
### 21.8 Rehydrate：恢复运行状态
### 21.9 按需发现 MCP 能力
### 21.10 延迟加载工具定义
### 21.11 MCP 返回结果的压缩与隔离
### 21.12 示例：研究 Agent 的上下文生命周期

## 第22章 Memory 设计

### 22.1 工作记忆
### 22.2 短期记忆
### 22.3 长期记忆
### 22.4 情景记忆
### 22.5 语义记忆
### 22.6 程序性记忆
### 22.7 用户偏好记忆
### 22.8 记忆写入策略
### 22.9 记忆检索策略
### 22.10 记忆污染与遗忘
### 22.11 示例：长期记忆的写入判断

## 第23章 长任务中的上下文管理

### 23.1 上下文窗口耗尽
### 23.2 滚动摘要
### 23.3 任务账本
### 23.4 文件系统作为外部记忆
### 23.5 Checkpoint
### 23.6 跨会话恢复
### 23.7 子任务上下文隔离
### 23.8 Progressive Disclosure
### 23.9 Skills 与按需加载

---

# 第五篇：Agent Harness 基础——先建立智能体的运行底座

## 第24章 为什么 Agent 必须先有 Harness 底座

### 24.1 模型不等于 Agent 产品
### 24.2 Prompt、Context、Loop 与 Graph 的整合需求
### 24.3 原型与生产系统之间的差距
### 24.4 长任务的可靠运行
### 24.5 工具、权限与执行环境
### 24.6 可观测、可恢复与可评估
### 24.7 Harness Engineering 的目标

## 第25章 Agent Harness 的组成

### 25.1 Model Adapter
### 25.2 System Instructions
### 25.3 Context Manager
### 25.4 Memory Manager
### 25.5 Tool Registry
### 25.6 Agent Loop
### 25.7 Workflow／Graph Runtime
### 25.8 Middleware 与 Hooks
### 25.9 State Store
### 25.10 Sandbox
### 25.11 Permission System
### 25.12 Checkpoint 与恢复
### 25.13 Tracing 与日志
### 25.14 Evaluation System
### 25.15 示例：最小 Harness 的组件与数据流

## 第26章 Harness 中的执行环境

### 26.1 本地执行
### 26.2 容器与沙箱
### 26.3 文件系统
### 26.4 Shell 与代码执行
### 26.5 浏览器环境
### 26.6 外部 API
### 26.7 凭证隔离
### 26.8 网络策略
### 26.9 资源限制
### 26.10 环境快照与迁移

## 第27章 Harness 中的控制机制

### 27.1 Pre-Tool Hook
### 27.2 Post-Tool Hook
### 27.3 Pre-Completion Check
### 27.4 Loop Detection
### 27.5 Context Compaction
### 27.6 Guardrails
### 27.7 Policy Enforcement
### 27.8 Human Approval
### 27.9 Retry 与 Recovery
### 27.10 Durable Execution

## 第28章 Harness 中的 MCP 管理

### 28.1 MCP Client Manager
### 28.2 MCP Server Registry
### 28.3 MCP Capability Discovery
### 28.4 MCP Connection Lifecycle
### 28.5 MCP Tool 与 Context Adapter
### 28.6 本地 Server 进程管理
### 28.7 远程 Server 连接管理
### 28.8 协议版本兼容
### 28.9 能力缓存与刷新
### 28.10 Server 健康检查
### 28.11 超时、重试与熔断
### 28.12 多 Server 路由
### 28.13 调用审计与故障隔离

---

# 第六篇：Loop Engineering——在 Harness 上设计持续行动与多层反馈

## 第29章 为什么单次推理必须演进为循环

### 29.1 复杂任务无法一次完成
### 29.2 行动结果具有不确定性
### 29.3 Agent 必须观察环境变化
### 29.4 错误需要被发现和修复
### 29.5 长任务需要持续推进
### 29.6 Agent Loop 的价值与成本

## 第30章 基础 Agent Loop

### 30.1 接收目标
### 30.2 获取上下文
### 30.3 分析当前状态
### 30.4 选择下一步行动
### 30.5 调用工具
### 30.6 读取观察结果
### 30.7 更新状态
### 30.8 判断是否完成
### 30.9 返回结果
### 30.10 示例：代码修复任务的基础 Agent Loop

## 第31章 循环中的控制机制

### 31.1 最大步数
### 31.2 Token 与成本预算
### 31.3 时间预算
### 31.4 重试策略
### 31.5 超时处理
### 31.6 退避与降级
### 31.7 完成条件
### 31.8 中止条件
### 31.9 人工介入条件

## 第32章 循环的主要模式

### 32.1 Plan—Act—Observe
### 32.2 Plan—Execute—Replan
### 32.3 Generate—Evaluate—Refine
### 32.4 Search—Read—Synthesize
### 32.5 Build—Test—Fix
### 32.6 Draft—Review—Revise
### 32.7 Supervisor—Worker
### 32.8 Ralph Loop
### 32.9 Hill-Climbing Loop
### 32.10 示例：根据任务选择循环模式
### 32.11 循环模式的层级关系与组合方式

## 第33章 多层循环与 Loop Stack

### 33.1 工具调用循环
### 33.2 任务执行循环
### 33.3 验证修复循环
### 33.4 上下文压缩循环
### 33.5 子 Agent 协作循环
### 33.6 人机反馈循环
### 33.7 Harness 优化循环
### 33.8 不同循环之间的嵌套关系

## 第34章 Loop Engineering 的失败模式

### 34.1 Doom Loop
### 34.2 无意义重试
### 34.3 过早结束
### 34.4 无法判断完成
### 34.5 计划漂移
### 34.6 错误累积
### 34.7 成本失控
### 34.8 循环检测与恢复

---

# 第七篇：Workflow 与 Graph Engineering——控制复杂任务的结构

## 第35章 为什么仅靠自由循环还不够

### 35.1 自主性与可预测性的冲突
### 35.2 业务流程需要确定性
### 35.3 不同步骤需要不同模型与工具
### 35.4 状态需要显式管理
### 35.5 失败需要从指定位置恢复
### 35.6 审批与合规节点
### 35.7 从 Agent Loop 走向 Workflow 与 Graph

## 第36章 Workflow 与 Agent 的区别

### 36.1 预定义路径
### 36.2 模型自主路径
### 36.3 确定性节点
### 36.4 模型节点
### 36.5 Agent 节点
### 36.6 Workflow 与 Agent 的组合
### 36.7 如何选择自主程度
### 36.8 Workflow、Graph 与 Agent 的控制权比较

## 第37章 常见工作流模式

### 37.1 Sequential Workflow
### 37.2 Prompt Chaining
### 37.3 Routing
### 37.4 Parallelization
### 37.5 Map—Reduce
### 37.6 Orchestrator—Workers
### 37.7 Evaluator—Optimizer
### 37.8 Human-in-the-Loop
### 37.9 Approval Workflow
### 37.10 Fallback Workflow
### 37.11 示例：客服场景中的工作流模式

## 第38章 Graph Engineering 的核心概念

### 38.1 节点
### 38.2 边
### 38.3 条件分支
### 38.4 循环边
### 38.5 状态
### 38.6 Checkpoint
### 38.7 Interrupt
### 38.8 Resume
### 38.9 子图
### 38.10 动态图
### 38.11 示例：退款处理 Graph

## 第39章 Graph Engineering 的设计方法

### 39.1 确定任务边界
### 39.2 识别确定性步骤
### 39.3 识别需要模型判断的步骤
### 39.4 识别需要自主 Agent 的步骤
### 39.5 定义共享状态
### 39.6 定义节点输入与输出
### 39.7 定义路由条件
### 39.8 定义错误恢复路径
### 39.9 定义人工审批节点
### 39.10 定义可观测性边界

## 第40章 Graph Engineering 的取舍

### 40.1 图结构与自由循环
### 40.2 显式编排与模型自主规划
### 40.3 可预测性与适应性
### 40.4 开发复杂度与运行可靠性
### 40.5 静态图与动态任务
### 40.6 何时不应该使用 Graph
### 40.7 Graph 与 Harness 的边界
### 40.8 确定性节点、模型节点与 Agent 节点的选择

---

# 第八篇：Multi-Agent——从一个 Agent 到多个专业角色

## 第41章 为什么出现 Multi-Agent

### 41.1 单 Agent 的上下文负担
### 41.2 工具数量过多
### 41.3 专业能力之间的冲突
### 41.4 复杂任务的并行化需求
### 41.5 独立验证与交叉检查
### 41.6 权限隔离
### 41.7 Multi-Agent 带来的新复杂度

## 第42章 Multi-Agent 架构模式

### 42.1 Supervisor—Worker
### 42.2 Planner—Executor
### 42.3 Researcher—Writer—Reviewer
### 42.4 Router—Specialists
### 42.5 Debate
### 42.6 Voting
### 42.7 Peer-to-Peer
### 42.8 Hierarchical Agents
### 42.9 Dynamic Agent Generation
### 42.10 示例：研究报告的 Multi-Agent 分工
### 42.11 Multi-Agent 模式的任务分解权、通信拓扑与汇总方式

## 第43章 多 Agent 协作机制

### 43.1 任务分解
### 43.2 能力发现
### 43.3 任务委派
### 43.4 上下文传递
### 43.5 结果聚合
### 43.6 冲突处理
### 43.7 共享记忆
### 43.8 隔离工作区
### 43.9 并发控制
### 43.10 失败接管

## 第44章 Multi-Agent 的适用边界

### 44.1 单 Agent 可以完成的任务
### 44.2 多 Agent 的额外成本
### 44.3 沟通损耗
### 44.4 上下文丢失
### 44.5 错误传播
### 44.6 伪并行与重复劳动
### 44.7 选择单 Agent、Graph 或 Multi-Agent

---

# 第九篇：Harness Engineering 进阶——从运行底座到系统优化

## 第45章 Harness Engineering 的优化目标

### 45.1 任务成功率
### 45.2 结果质量
### 45.3 Token 效率
### 45.4 延迟
### 45.5 运行成本
### 45.6 安全性
### 45.7 可恢复性
### 45.8 可维护性
### 45.9 可迁移性
### 45.10 模型升级适应性
### 45.11 Harness 优化目标的冲突与保护线

## 第46章 Harness 与其他工程范式的关系

### 46.1 Harness 与 Prompt Engineering
### 46.2 Harness 与 Context Engineering
### 46.3 Harness 与 Tool Engineering
### 46.4 Harness 与 MCP
### 46.5 Harness 与 Loop Engineering
### 46.6 Harness 与 Graph Engineering
### 46.7 Harness 与 Multi-Agent
### 46.8 Harness 与传统应用框架
### 46.9 Harness 作为 Agent 的运行时系统

---

# 第十篇：Evaluation 与 Observability——从“看起来能用”到“可证明可靠”

## 第47章 为什么 Agent 必须被评估

### 47.1 非确定性系统的测试难题
### 47.2 最终答案正确但过程危险
### 47.3 单次成功与稳定成功
### 47.4 离线评估与在线评估
### 47.5 评估如何驱动 Harness 演进

## 第48章 Agent 评估体系

### 48.1 任务完成率
### 48.2 答案正确性
### 48.3 工具选择准确率
### 48.4 过程合规性
### 48.5 轨迹质量
### 48.6 成本与延迟
### 48.7 恢复能力
### 48.8 安全指标
### 48.9 用户体验指标
### 48.10 长任务评估
### 48.11 示例：代码 Agent 的多层评估指标

## 第49章 Trace 与失败分析

### 49.1 Prompt Trace
### 49.2 Tool Trace
### 49.3 MCP Trace
### 49.4 State Trace
### 49.5 Graph Trace
### 49.6 Multi-Agent Trace
### 49.7 Context Trace
### 49.8 失败模式分类
### 49.9 根因分析
### 49.10 回归测试与评估数据集

## 第50章 Eval-Driven Harness Engineering

### 50.1 建立基线
### 50.2 收集失败轨迹
### 50.3 聚类失败模式
### 50.4 提出 Harness 改进
### 50.5 运行对照实验
### 50.6 防止评估集过拟合
### 50.7 持续回归
### 50.8 Harness Hill-Climbing

---

# 第十一篇：安全与生产化——Agent 进入真实业务系统

## 第51章 Agent 特有的安全问题

### 51.1 Prompt Injection
### 51.2 间接提示词注入
### 51.3 数据泄露
### 51.4 越权工具调用
### 51.5 恶意工具结果
### 51.6 模型生成代码的风险
### 51.7 Memory Poisoning
### 51.8 Multi-Agent 信任边界

## 第52章 MCP 特有的安全问题

### 52.1 恶意 MCP Server
### 52.2 工具描述注入
### 52.3 Tool Poisoning
### 52.4 Resource Poisoning
### 52.5 过度权限申请
### 52.6 凭证泄露与 Token 透传风险
### 52.7 Server 间数据泄露
### 52.8 Legacy Sampling/Elicitation 与现代 MRTR 滥用
### 52.9 Elicitation 欺骗
### 52.10 本地 MCP Server 的代码执行风险

## 第53章 Agent 与 MCP 权限设计

### 53.1 最小权限原则
### 53.2 只读与写入权限
### 53.3 工具级权限
### 53.4 数据级权限
### 53.5 临时凭证
### 53.6 高风险操作审批
### 53.7 用户授权与知情同意
### 53.8 OAuth 与远程 MCP Server
### 53.9 Tool、Resource 与 Prompt 的权限差异
### 53.10 Host、Client 与 Server 的信任边界
### 53.11 权限撤销与连接回收
### 53.12 审计日志
### 53.13 示例：邮件工具的最小权限设计

## 第54章 生产级 Agent 架构

### 54.1 API 层
### 54.2 Agent Runtime
### 54.3 Context Service
### 54.4 Memory Service
### 54.5 Tool Gateway
### 54.6 MCP Gateway
### 54.7 Workflow／Graph Engine
### 54.8 Sandbox Runtime
### 54.9 State 与 Checkpoint Store
### 54.10 Evaluation Platform
### 54.11 Observability Platform
### 54.12 Human Operations Console

## 第55章 MCP Gateway 与企业治理

### 55.1 MCP Server Registry
### 55.2 Server 准入机制
### 55.3 能力白名单
### 55.4 集中认证与授权
### 55.5 流量控制
### 55.6 数据脱敏
### 55.7 调用审计
### 55.8 版本治理
### 55.9 安全扫描
### 55.10 Server 下线与替换

## 第56章 生产化工程问题

### 56.1 并发与任务队列
### 56.2 幂等性
### 56.3 Durable Execution
### 56.4 故障恢复
### 56.5 限流与预算
### 56.6 模型路由
### 56.7 缓存
### 56.8 版本管理
### 56.9 灰度发布
### 56.10 回滚策略

---

# 第十二篇：完整演进路线与架构选择

## 第57章 Agent 工程范式的演进全景

### 57.1 单次 LLM 调用
### 57.2 Prompt Engineering
### 57.3 Tool Calling
### 57.4 RAG
### 57.5 MCP 与标准化能力接入
### 57.6 基础 Agent Loop
### 57.7 Context Engineering
### 57.8 Loop Engineering
### 57.9 Workflow Engineering
### 57.10 Graph Engineering
### 57.11 Multi-Agent Engineering
### 57.12 Harness Engineering
### 57.13 Eval-Driven Agent Engineering

## 第58章 每轮演进解决的问题

### 58.1 从不会做，到能够理解任务
### 58.2 从只会说，到能够行动
### 58.3 从私有接入，到标准化连接外部能力
### 58.4 从单步行动，到持续完成任务
### 58.5 从上下文混乱，到按需获取信息
### 58.6 从自由探索，到受控执行
### 58.7 从单体能力，到专业化协作
### 58.8 从演示原型，到可靠生产系统
### 58.9 从经验调试，到数据驱动优化

## 第59章 架构选择方法

### 59.1 是否需要使用 LLM
### 59.2 是否需要 Agent
### 59.3 是否需要工具
### 59.4 是否需要 RAG
### 59.5 是否需要 MCP
### 59.6 是否需要循环
### 59.7 是否需要 Graph
### 59.8 是否需要 Multi-Agent
### 59.9 是否需要完整 Harness
### 59.10 复杂度递增原则
### 59.11 成本、延迟、可靠性与自主性的平衡
### 59.12 示例：按失败模式逐级选择架构

## 第60章 MCP 的架构选择方法

### 60.1 直接调用 API 与 Function Calling
### 60.2 Function Calling 与 MCP
### 60.3 是否需要自建 MCP Server
### 60.4 本地 MCP 与远程 MCP
### 60.5 单个 MCP Server 与 MCP Gateway
### 60.6 固定工具集与动态能力发现
### 60.7 MCP 的收益与额外复杂度
### 60.8 示例：API、Function Calling、MCP 与 Gateway 的选择

## 第61章 Agent 成熟度模型

### 61.1 作者建议声明：非行业标准
### 61.2 L0—L10 能力与升级触发条件
### 61.3 成熟度不是采购清单

# 第十三篇：学习实践路线

## 第62章 入门实践：构建最小 Agent

### 62.1 可运行的 Python 最小 Agent
### 62.2 结构化决策、工具白名单与最大步数
### 62.3 六类正常与异常测试

## 第63章 MCP 实践：标准化连接外部能力

### 63.1 明确协议版本与现代/兼容模式
### 63.2 请求 `_meta`、可选 discover 与能力调用
### 63.3 STDIO 与 Streamable HTTP
### 63.4 MRTR input_required 重试实践
### 63.5 版本回退、安全与幂等演练

## 第64章 进阶实践：构建可靠 Agent

### 64.1 动态上下文
### 64.2 短期与长期记忆
### 64.3 任务规划
### 64.4 自我验证
### 64.5 失败重试
### 64.6 人工审批
### 64.7 Checkpoint 与恢复

## 第65章 高阶实践：构建 Agent Harness

### 65.1 模型与工具抽象
### 65.2 Context Manager
### 65.3 Loop Runtime
### 65.4 Graph Workflow
### 65.5 MCP Client Manager
### 65.6 Sandbox
### 65.7 Tracing
### 65.8 Evaluation
### 65.9 权限与安全控制
### 65.10 Durable Execution
### 65.11 生产部署

## 第66章 综合案例设计

### 66.1 深度研究 Agent
### 66.2 编程 Agent
### 66.3 数据分析 Agent
### 66.4 客服 Agent
### 66.5 文档处理 Agent
### 66.6 企业流程 Agent
### 66.7 浏览器操作 Agent
### 66.8 MCP 企业能力中台
### 66.9 多 Agent 协作系统

---

# 附录

## 附录A：核心术语表
## 附录B：Agent 架构模式索引
## 附录C：常见失败模式索引
## 附录D：Prompt Engineering 检查清单
## 附录E：Context Engineering 检查清单
## 附录F：Loop Engineering 检查清单
## 附录G：Graph Engineering 检查清单
## 附录H：Harness Engineering 检查清单
## 附录I：Agent 安全检查清单
## 附录J：Agent 评估指标清单
## 附录K：技术框架与工具生态

### K.1 LangChain 与 LangGraph
### K.2 AutoGen AgentChat 与 Core
### K.3 CrewAI Crews 与 Flows
### K.4 框架定位、适用场景与选择方法

## 附录L：延伸阅读与参考资料
## 附录M：MCP 核心术语表
## 附录N：MCP 消息与生命周期速查
## 附录O：MCP Tools、Resources、Prompts 对照表
## 附录P：MCP Server 设计检查清单
## 附录Q：MCP Client 设计检查清单
## 附录R：MCP 安全检查清单
## 附录S：常见 MCP Server 类型与使用场景
## 附录T：AI Agent 发展时间线
### T.1 传统 Agent：概念早于大语言模型
### T.2 2017—2022：LLM Agent 技术前史
### T.3 2023—2026：产品、工程与协议演进
### T.4 MCP 2025-era 与 2026-07-28 版本对照
