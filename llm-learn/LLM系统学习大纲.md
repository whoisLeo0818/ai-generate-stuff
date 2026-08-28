# LLM 系统学习大纲

## 1. LLM 发展历史

### 1.1 演进主线

### 1.2 关键阶段与发现

### 1.3 应建立的历史观

---

## 2. LLM 技术原理与核心名词

### 2.1 从文本到下一个 Token

### 2.2 Transformer 的四个核心部件

#### 2.2.1 自注意力

#### 2.2.2 多头注意力

#### 2.2.3 前馈网络

#### 2.2.4 残差连接与归一化

### 2.3 Tokenizer 与上下文

#### 2.3.1 BPE、WordPiece 与 SentencePiece

#### 2.3.2 Context Window

#### 2.3.3 Chat Template

#### 2.3.4 BOS、EOS 与 PAD

### 2.4 训练、微调与对齐

#### 2.4.1 预训练

#### 2.4.2 监督微调（SFT）

#### 2.4.3 LoRA 与参数高效微调

#### 2.4.4 RLHF

#### 2.4.5 PPO

#### 2.4.6 DPO

### 2.5 推理优化名词

#### 2.5.1 Prefill 与 Decode

#### 2.5.2 KV Cache

#### 2.5.3 PagedAttention

#### 2.5.4 FlashAttention

#### 2.5.5 Continuous Batching

#### 2.5.6 Prefix Caching

#### 2.5.7 Chunked Prefill

#### 2.5.8 Speculative Decoding

#### 2.5.9 CUDA Graph

### 2.6 量化与生成

#### 2.6.1 FP32、FP16、BF16 与 FP8

#### 2.6.2 INT8 与 INT4

#### 2.6.3 GPTQ、AWQ 与 GGUF

#### 2.6.4 Temperature、Top-K、Top-P 与 Min-P

#### 2.6.5 重复惩罚与停止条件

---

## 3. 并行计算：DP、TP、PP、EP、SP、CP 与 DCP

### 3.1 并行计算的切分对象

### 3.2 数据并行（DP，Data Parallelism）

### 3.3 张量并行（TP，Tensor Parallelism）

### 3.4 流水线并行（PP，Pipeline Parallelism）

### 3.5 专家并行（EP，Expert Parallelism）

### 3.6 序列并行（SP，Sequence Parallelism）

### 3.7 上下文并行（CP，Context Parallelism）

### 3.8 解码上下文并行（DCP，Decode Context Parallelism）

### 3.9 All-Reduce、All-Gather、Reduce-Scatter 与 All-to-All

### 3.10 NCCL、PCIe、NVLink、NVSwitch 与 RDMA

### 3.11 多维混合并行

### 3.12 并行策略选择方法

---

## 4. 常用推理框架比较

### 4.1 推理框架的产品层级与定位

### 4.2 Hugging Face Transformers

### 4.3 vLLM

### 4.4 SGLang

### 4.5 TensorRT-LLM

### 4.6 Text Generation Inference（TGI）

### 4.7 llama.cpp

### 4.8 ONNX Runtime

### 4.9 Triton Inference Server

### 4.10 框架能力对比

#### 4.10.1 模型与硬件兼容性

#### 4.10.2 并行与量化支持

#### 4.10.3 延迟、吞吐与长上下文

#### 4.10.4 API、监控与运维成本

### 4.11 公平的框架选型流程

---

## 5. LLM 性能评测

### 5.1 性能评测的背景与目标

### 5.2 核心性能指标

#### 5.2.1 TTFT

#### 5.2.2 TPOT

#### 5.2.3 ITL

#### 5.2.4 End-to-End Latency

#### 5.2.5 Request Throughput

#### 5.2.6 Token Throughput

#### 5.2.7 Goodput

#### 5.2.8 P50、P95 与 P99

### 5.3 性能工具分工

#### 5.3.1 工具选择标准

#### 5.3.2 vLLM Benchmark CLI

#### 5.3.3 EvalScope

#### 5.3.4 AISBench Benchmark

#### 5.3.5 GenAI-Perf

#### 5.3.6 Triton Performance Analyzer

#### 5.3.7 MLPerf Inference

#### 5.3.8 Locust 与 k6

#### 5.3.9 Nsight Systems 与 PyTorch Profiler

#### 5.3.10 Prometheus、Grafana 与 DCGM Exporter

### 5.4 可复现的性能测试方法

#### 5.4.1 测试环境与配置记录

#### 5.4.2 模型预热

#### 5.4.3 输入与输出长度设计

#### 5.4.4 并发与请求率设计

#### 5.4.5 饱和点与性能拐点测试

#### 5.4.6 资源指标采集

### 5.5 性能测试常见误判

### 5.6 EvalScope 性能测试使用指南

#### 5.6.1 适用场景

#### 5.6.2 安装与检查

#### 5.6.3 固定长度并发梯度测试

#### 5.6.4 关键参数说明

#### 5.6.5 固定并发与固定请求率的区别

#### 5.6.6 性能结果与拐点分析

#### 5.6.7 保证结果可比性的注意事项

---

## 6. LLM 精度与质量评测

### 6.1 多维评测体系

### 6.2 不同任务的评测指标

#### 6.2.1 Accuracy、Precision、Recall 与 F1

#### 6.2.2 Exact Match

#### 6.2.3 Perplexity

#### 6.2.4 BLEU、ROUGE 与 BERTScore

#### 6.2.5 pass@k 与单元测试通过率

#### 6.2.6 Pairwise Win Rate 与 LLM-as-a-Judge

#### 6.2.7 安全性指标

### 6.3 RAG 分层评测

#### 6.3.1 Retrieval Recall、MRR 与 NDCG

#### 6.3.2 Context Precision 与 Context Recall

#### 6.3.3 Faithfulness 与 Answer Relevancy

#### 6.3.4 Citation Correctness

### 6.4 精度评测工具及其边界

#### 6.4.1 lm-evaluation-harness

#### 6.4.2 Hugging Face Evaluate

#### 6.4.3 OpenCompass 与 LightEval

#### 6.4.4 EvalScope 与 AISBench

#### 6.4.5 Ragas、DeepEval 与 Promptfoo

### 6.5 EvalScope 综合评测能力与使用方式

#### 6.5.1 EvalScope 整体架构与评测流程

#### 6.5.2 文本 LLM 能力评测

#### 6.5.3 数学、推理、知识与指令遵循评测

#### 6.5.4 Benchmark 查询与选择

#### 6.5.5 规则评分与 LLM-as-a-Judge

#### 6.5.6 代码生成与可执行评测

#### 6.5.7 多模态 VLM 评测

#### 6.5.8 AIGC 图像、视频与语音评测

#### 6.5.9 Embedding 与 Reranker 评测

#### 6.5.10 RAG 分层评测

#### 6.5.11 Agent 与工具调用评测

#### 6.5.12 Arena 多模型对战

#### 6.5.13 安全、真实性与幻觉评测

#### 6.5.14 自定义业务数据集

#### 6.5.15 Native、OpenCompass、VLMEvalKit、RAGEval 与 ThirdParty 后端

#### 6.5.16 报告、预测记录与可视化服务

#### 6.5.17 EvalScope 推荐工作流

### 6.6 企业评测集建设

### 6.7 LLM-as-a-Judge 的可靠使用方法

---

## 7. vLLM 使用、参数与性能调优

### 7.1 vLLM 核心架构与工作原理

#### 7.1.1 PagedAttention

#### 7.1.2 KV Cache Manager

#### 7.1.3 Scheduler

#### 7.1.4 Continuous Batching

### 7.2 环境安装与服务启动

#### 7.2.1 Python 安装

#### 7.2.2 Docker 部署

#### 7.2.3 OpenAI 兼容服务

#### 7.2.4 离线批量推理

### 7.3 参数分组与含义

#### 7.3.1 模型与精度参数

#### 7.3.2 上下文与显存参数

#### 7.3.3 调度与批处理参数

#### 7.3.4 并行参数

#### 7.3.5 生成参数

### 7.4 vLLM 性能调优目标

#### 7.4.1 TTFT 调优

#### 7.4.2 TPOT 与 ITL 调优

#### 7.4.3 请求与 Token 吞吐调优

#### 7.4.4 Goodput 与尾延迟调优

#### 7.4.5 显存和 KV Cache 容量调优

#### 7.4.6 GPU 利用率、功耗与成本调优

### 7.5 性能调优顺序

#### 7.5.1 定义 SLO 与工作负载

#### 7.5.2 建立最小性能基线

#### 7.5.3 确定显存容量边界

#### 7.5.4 调整并发与批处理

#### 7.5.5 优化 Prefix Caching 与 Chunked Prefill

#### 7.5.6 优化 DP、TP、PP 与 EP 拓扑

#### 7.5.7 寻找性能拐点

### 7.6 性能症状与瓶颈定位

#### 7.6.1 KV Cache 容量不足

#### 7.6.2 高并发显存受限

#### 7.6.3 TTFT 过高

#### 7.6.4 TPOT 或 ITL 过高

#### 7.6.5 聚合吞吐不足

#### 7.6.6 吞吐高但 Goodput 低

#### 7.6.7 Prefix Cache 收益低

#### 7.6.8 多 GPU 扩展效率低

#### 7.6.9 长短请求相互干扰

### 7.7 vLLM 性能压测

---

## 8. 生产部署、可观测性与综合实践

### 8.1 生产级 LLM 服务架构

### 8.2 API 网关、鉴权、限流与请求队列

### 8.3 模型路由、负载均衡与多副本

### 8.4 模型版本、灰度发布与回滚

### 8.5 可观测性体系

#### 8.5.1 业务指标

#### 8.5.2 用户体验指标

#### 8.5.3 推理引擎指标

#### 8.5.4 GPU 与系统资源指标

### 8.6 综合实验

#### 8.6.1 推理框架对比实验

#### 8.6.2 DP、TP、PP 与 EP 对比实验

#### 8.6.3 调度与缓存实验

#### 8.6.4 量化性能与精度实验

#### 8.6.5 容量规划实验

### 8.7 最终验收标准

---

## 附录

### 附录 A：缩写速查

### 附录 B：引用、版本与实验复现原则
