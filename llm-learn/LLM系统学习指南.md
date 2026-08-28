# LLM 系统学习指南：从原理、并行到 vLLM 部署与评测

> 版本：2026-08-26  
> 定位：面向具备 Python 基础的学习者，建立“模型原理—推理系统—评测—生产部署”的完整知识链。  
> 阅读提示：文中的性能结论都是条件性的；比较框架时必须固定模型、精度、硬件、输入/输出长度和负载。

## 目录

1. [LLM 发展历史](#1-llm-发展历史)
2. [LLM 技术原理与核心名词](#2-llm-技术原理与核心名词)
3. [并行计算：DP、TP、PP、EP、SP、CP 与 DCP](#3-并行计算-dp-tp-pp-ep-sp-cp-与-dcp)
4. [常用推理框架比较](#4-常用推理框架比较)
5. [LLM 性能评测](#5-llm-性能评测)
6. [LLM 精度与质量评测](#6-llm-精度与质量评测)
7. [vLLM 使用、参数与调优](#7-vllm-使用-参数与调优)
8. [生产部署、可观测性与综合实践](#8-生产部署-可观测性与综合实践)

---

## 1. LLM 发展历史

### 1.1 演进主线

语言模型的目标可以概括为：给定已有文本，估计下一个词或 Token 的概率。早期 N-gram 只查看固定长度的局部窗口；RNN/LSTM 用递归状态保存历史，但长距离信息容易衰减，且按时间步顺序计算，难以并行。2017 年 Transformer 用自注意力直接建立任意 Token 之间的联系，并允许训练时并行处理整个序列，成为现代 LLM 的基础。

<svg class="chapter-figure" viewBox="0 0 1120 260" role="img" aria-label="语言模型技术演进图">
  <defs><marker id="arrow1" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#64748b"/></marker></defs>
  <rect x="20" y="75" width="150" height="90" rx="16" fill="#e0f2fe" stroke="#0284c7"/><text x="95" y="110" text-anchor="middle" font-weight="700">统计语言模型</text><text x="95" y="138" text-anchor="middle">N-gram</text>
  <rect x="205" y="75" width="150" height="90" rx="16" fill="#ede9fe" stroke="#7c3aed"/><text x="280" y="110" text-anchor="middle" font-weight="700">神经语言模型</text><text x="280" y="138" text-anchor="middle">RNN / LSTM</text>
  <rect x="390" y="75" width="150" height="90" rx="16" fill="#dcfce7" stroke="#16a34a"/><text x="465" y="110" text-anchor="middle" font-weight="700">Transformer</text><text x="465" y="138" text-anchor="middle">Self-Attention</text>
  <rect x="575" y="75" width="150" height="90" rx="16" fill="#fef3c7" stroke="#d97706"/><text x="650" y="110" text-anchor="middle" font-weight="700">预训练模型</text><text x="650" y="138" text-anchor="middle">BERT / GPT / T5</text>
  <rect x="760" y="75" width="150" height="90" rx="16" fill="#fee2e2" stroke="#dc2626"/><text x="835" y="110" text-anchor="middle" font-weight="700">指令与对齐</text><text x="835" y="138" text-anchor="middle">SFT / RLHF / DPO</text>
  <rect x="945" y="75" width="150" height="90" rx="16" fill="#f1f5f9" stroke="#475569"/><text x="1020" y="105" text-anchor="middle" font-weight="700">系统化能力</text><text x="1020" y="132" text-anchor="middle">MoE / 多模态</text><text x="1020" y="153" text-anchor="middle">推理 / Agent</text>
  <g stroke="#64748b" stroke-width="2" marker-end="url(#arrow1)"><line x1="170" y1="120" x2="200" y2="120"/><line x1="355" y1="120" x2="385" y2="120"/><line x1="540" y1="120" x2="570" y2="120"/><line x1="725" y1="120" x2="755" y2="120"/><line x1="910" y1="120" x2="940" y2="120"/></g>
  <text x="20" y="215" fill="#475569">关键变化：局部统计 → 可学习表示 → 全局依赖 → 大规模自监督预训练 → 按人类意图行动 → 模型与系统协同</text>
</svg>

### 1.2 关键阶段与发现

| 阶段 | 要解决的问题 | 关键发现 | 局限 |
|---|---|---|---|
| N-gram | 计算词序列概率 | 语言的局部共现可以统计建模 | 组合爆炸、无法可靠处理长依赖 |
| RNN/LSTM | 用连续状态表示历史 | 表示可以从数据中学习 | 顺序计算限制并行；长依赖仍困难 |
| Attention/Seq2Seq | 让生成端按需查看输入 | 不必把全部输入压进单一向量 | 早期仍常与循环网络绑定 |
| Transformer | 提高并行性并建模全局关系 | Attention 可以成为主要序列算子 | 标准注意力对序列长度呈二次增长 |
| 预训练基础模型 | 降低每项任务的数据成本 | 大规模自监督学习可迁移到多任务 | 预训练目标不等于遵循用户意图 |
| 指令微调与对齐 | 让模型按指令、安全地回答 | SFT 和偏好反馈能显著改变行为 | 对齐受数据、标注者和评测方法约束 |

GPT-3 展示了模型规模扩大后，单靠提示和少量示例即可完成多种任务的能力，但论文也明确记录了失败任务和训练数据污染等方法学问题。InstructGPT 的重要发现不是“参数越多越好”，而是在人类偏好评测中，经过 SFT 与 RLHF 的较小模型可以胜过未对齐的大模型。这说明预训练能力与可用行为是两个不同层次。

### 1.3 应建立的历史观

- LLM 不是突然出现的单一发明，而是表示学习、注意力、规模化训练、数据工程和硬件系统共同演进的结果。
- Scaling Law 描述的是特定条件下损失随模型、数据和计算量变化的经验规律，不保证任何下游能力都单调增长。
- Chat 模型通常经历预训练、指令微调和偏好优化；“会续写文本”和“会遵循意图”不能混为一谈。
- MoE 通过条件激活部分专家扩大总参数量，但引入路由、负载均衡和 All-to-All 通信问题。

### 本章来源

1. Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
2. Devlin et al., [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805), 2018.
3. Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165), 2020.
4. Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361), 2020.
5. Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), 2022.

---

## 2. LLM 技术原理与核心名词

### 2.1 从文本到下一个 Token

LLM 实际处理的是 Token ID，而不是直接处理文字。Tokenizer 把文本切成子词或字节单元；Embedding 把离散 ID 映射为向量；多层 Transformer 更新每个位置的表示；输出层产生整个词表上的 logits；采样器再决定下一个 Token。新 Token 被追加到上下文后，生成过程继续。

<svg class="chapter-figure" viewBox="0 0 1120 330" role="img" aria-label="LLM 从文本到生成 Token 的流程">
  <defs><marker id="arrow2" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#334155"/></marker></defs>
  <g font-size="16"><rect x="25" y="55" width="150" height="70" rx="14" fill="#e0f2fe" stroke="#0284c7"/><text x="100" y="85" text-anchor="middle" font-weight="700">输入文本</text><text x="100" y="108" text-anchor="middle">“大模型”</text>
  <rect x="215" y="55" width="150" height="70" rx="14" fill="#ede9fe" stroke="#7c3aed"/><text x="290" y="85" text-anchor="middle" font-weight="700">Tokenizer</text><text x="290" y="108" text-anchor="middle">Token IDs</text>
  <rect x="405" y="55" width="150" height="70" rx="14" fill="#dcfce7" stroke="#16a34a"/><text x="480" y="85" text-anchor="middle" font-weight="700">Embedding</text><text x="480" y="108" text-anchor="middle">向量序列</text>
  <rect x="595" y="40" width="180" height="100" rx="14" fill="#fef3c7" stroke="#d97706"/><text x="685" y="75" text-anchor="middle" font-weight="700">Transformer × N</text><text x="685" y="101" text-anchor="middle">Attention + FFN</text><text x="685" y="124" text-anchor="middle">Residual + Norm</text>
  <rect x="815" y="55" width="125" height="70" rx="14" fill="#fee2e2" stroke="#dc2626"/><text x="877" y="85" text-anchor="middle" font-weight="700">Logits</text><text x="877" y="108" text-anchor="middle">词表分数</text>
  <rect x="980" y="55" width="115" height="70" rx="14" fill="#f1f5f9" stroke="#475569"/><text x="1037" y="85" text-anchor="middle" font-weight="700">采样</text><text x="1037" y="108" text-anchor="middle">下个 Token</text></g>
  <g stroke="#334155" stroke-width="2" marker-end="url(#arrow2)"><line x1="175" y1="90" x2="210" y2="90"/><line x1="365" y1="90" x2="400" y2="90"/><line x1="555" y1="90" x2="590" y2="90"/><line x1="775" y1="90" x2="810" y2="90"/><line x1="940" y1="90" x2="975" y2="90"/><path d="M1037 130 C1037 235, 685 250, 685 145" fill="none"/></g>
  <text x="25" y="205" font-weight="700">一次生成分为：</text><rect x="160" y="175" width="390" height="95" rx="12" fill="#eef2ff" stroke="#6366f1"/><text x="180" y="205" font-weight="700">Prefill</text><text x="180" y="232">并行处理已有输入，建立各层 KV Cache</text><text x="180" y="256">长 Prompt 通常使首 Token 等待更久</text><rect x="580" y="175" width="500" height="95" rx="12" fill="#ecfeff" stroke="#0891b2"/><text x="600" y="205" font-weight="700">Decode</text><text x="600" y="232">逐步生成，复用 KV Cache，反复读取权重与缓存</text><text x="600" y="256">通常更受显存带宽、批量大小和通信影响</text>
</svg>

### 2.2 Transformer 的四个核心部件

**自注意力。** 对输入表示分别做线性变换得到 Query、Key、Value：

\[
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

点积随维度增大时方差会变大，除以 \(\sqrt{d_k}\) 可避免 softmax 过早进入极端饱和区。Decoder-only 模型还使用 causal mask，禁止当前位置看到未来 Token。

**多头注意力。** 将隐藏维度切成多个头分别计算，再拼接投影。不同头不被保证具有人类可解释的固定功能；“一个头负责语法、另一个头负责事实”只能在有分析证据时陈述。

**前馈网络（FFN）。** 对每个位置独立执行两次线性变换和非线性激活。现代模型可能使用 SwiGLU 等门控形式。MoE 通常用多个专家 FFN 替换单个稠密 FFN，并由路由器为每个 Token 选择少数专家。

**残差与归一化。** 残差连接为梯度和信息提供短路径；LayerNorm/RMSNorm 控制激活尺度。Pre-Norm 与 Post-Norm 的位置不同，会影响深层网络训练稳定性。

### 2.3 Tokenizer 与上下文

- **BPE/WordPiece/SentencePiece**：把常见片段保留为较长 Token，把罕见词拆成更小单元，在词表大小与序列长度之间折中。
- **Context Window**：模型一次可处理的最大 Token 范围，不等同于模型能在整个范围内保持同样好的检索和推理质量。
- **Chat Template**：把 role 和 message 转换为模型训练时见过的特殊格式。模板错配可能比采样参数更严重地破坏输出。
- **BOS/EOS/PAD**：序列开始、结束和补齐标记；服务端停止条件需要与模型配置一致。

### 2.4 训练、微调与对齐

**预训练**通常最小化下一个 Token 的交叉熵，使模型学习语言规律和数据中存在的知识，但该目标没有直接规定真实性、安全性或指令遵循。**SFT** 使用“指令—理想回答”示例训练目标行为。**LoRA** 冻结原权重 \(W\)，只学习低秩更新 \(\Delta W=BA\)，显著减少可训练参数，但低秩假设是否足够取决于任务和目标层。

**RLHF** 的经典流程是：收集示范做 SFT；对同一提示的多个回答做人类排序；训练奖励模型；用 PPO 在奖励与偏离参考模型的约束之间优化。**DPO** 从成对偏好数据直接构造分类式目标，避免显式训练奖励模型和在线 RL，但仍依赖偏好数据质量、参考策略和超参数。

### 2.5 推理优化名词

| 名词 | 它实际优化什么 | 容易产生的误解 |
|---|---|---|
| KV Cache | 保存历史 Token 的 K/V，避免 Decode 重算全部历史 | 它不会消除每层每 Token 的新计算，而且会占显存 |
| PagedAttention | 用固定块与映射表管理 KV Cache，减少碎片、支持共享 | 它是缓存管理/注意力实现，不会扩大模型的训练上下文能力 |
| FlashAttention | 通过分块减少 HBM 与片上 SRAM 间的数据搬运，结果仍是精确注意力 | 不是简单的“近似稀疏 Attention” |
| Continuous Batching | 每个调度步加入新请求、移除完成请求 | 批越大并不总更好，尾延迟可能上升 |
| Prefix Caching | 复用完全相同前缀的 KV 块 | 相似但不相同的文本不能直接命中 |
| Chunked Prefill | 将长 Prompt 的 Prefill 拆分，与 Decode 更灵活地调度 | 收益依赖负载，可能改变 TTFT/TPOT 权衡 |
| Speculative Decoding | 草稿模型先提议多个 Token，目标模型并行验证 | 结果分布是否严格保持取决于具体算法；接受率决定收益 |
| CUDA Graph | 捕获重复 GPU 工作以减少 CPU 启动开销 | 动态形状和不支持的算子会限制覆盖范围 |

FlashAttention 的关键发现是：实际耗时不只取决于 FLOPs；HBM 与片上内存之间的数据搬运同样关键。论文通过 tiling 减少 IO，而不是改变标准注意力的数学结果。

### 2.6 量化与生成

FP16/BF16 是常见半精度；BF16 指数范围与 FP32 相近，通常更不易溢出。INT8/INT4、FP8 等减少权重或缓存占用，但“位宽更低必然更快”并不成立：还取决于硬件指令、量化粒度、反量化开销和高效内核。GPTQ 偏向训练后逐层量化；AWQ 利用激活统计保护重要权重通道；GGUF 是 llama.cpp 生态常用的模型文件格式，不是一种单独的量化算法。

生成时，`temperature` 缩放 logits；`top_k` 保留前 K 个；`top_p` 保留累计概率达到阈值的最小候选集。它们改变的是采样分布，不会修复模型知识缺失。精度评测若希望可复现，通常采用确定性解码或固定种子，并保存完整模板和停止条件。

### 本章来源

1. Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
2. Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135).
3. Hu et al., [LoRA](https://arxiv.org/abs/2106.09685).
4. Ouyang et al., [InstructGPT](https://arxiv.org/abs/2203.02155).
5. Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290).
6. Kwon et al., [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180).

---

## 3. 并行计算：DP、TP、PP、EP、SP、CP 与 DCP

### 3.1 先问清楚：到底切分什么

并行缩写容易记混，最可靠的方法是问“被切分的是请求、层、层内张量、专家还是序列”。推理中的并行不只为加速：很多时候首先是为了让权重和 KV Cache 能装入有限显存。

<svg class="chapter-figure" viewBox="0 0 1120 480" role="img" aria-label="DP TP PP EP 并行方式对比">
  <text x="20" y="30" font-size="19" font-weight="700">同样是 4 张 GPU，不同并行切分的是不同对象</text>
  <g font-size="15"><text x="25" y="75" font-weight="700">DP：复制模型，切请求</text><g fill="#dbeafe" stroke="#2563eb"><rect x="25" y="90" width="120" height="60" rx="8"/><rect x="160" y="90" width="120" height="60" rx="8"/><rect x="295" y="90" width="120" height="60" rx="8"/><rect x="430" y="90" width="120" height="60" rx="8"/></g><g text-anchor="middle"><text x="85" y="118">GPU0 模型</text><text x="85" y="140">请求 A</text><text x="220" y="118">GPU1 模型</text><text x="220" y="140">请求 B</text><text x="355" y="118">GPU2 模型</text><text x="355" y="140">请求 C</text><text x="490" y="118">GPU3 模型</text><text x="490" y="140">请求 D</text></g>
  <text x="590" y="75" font-weight="700">TP：切同一层的矩阵</text><g fill="#ede9fe" stroke="#7c3aed"><rect x="590" y="90" width="120" height="60" rx="8"/><rect x="725" y="90" width="120" height="60" rx="8"/><rect x="860" y="90" width="120" height="60" rx="8"/><rect x="995" y="90" width="100" height="60" rx="8"/></g><g text-anchor="middle"><text x="650" y="125">W 分片 0</text><text x="785" y="125">W 分片 1</text><text x="920" y="125">W 分片 2</text><text x="1045" y="125">W 分片 3</text></g>
  <text x="25" y="210" font-weight="700">PP：切连续层，形成流水线</text><g fill="#dcfce7" stroke="#16a34a"><rect x="25" y="225" width="120" height="60" rx="8"/><rect x="160" y="225" width="120" height="60" rx="8"/><rect x="295" y="225" width="120" height="60" rx="8"/><rect x="430" y="225" width="120" height="60" rx="8"/></g><g text-anchor="middle"><text x="85" y="253">GPU0</text><text x="85" y="273">层 0–7</text><text x="220" y="253">GPU1</text><text x="220" y="273">层 8–15</text><text x="355" y="253">GPU2</text><text x="355" y="273">层 16–23</text><text x="490" y="253">GPU3</text><text x="490" y="273">层 24–31</text></g>
  <text x="590" y="210" font-weight="700">EP：切专家，Token 经路由器分发</text><g fill="#fef3c7" stroke="#d97706"><rect x="590" y="225" width="120" height="60" rx="8"/><rect x="725" y="225" width="120" height="60" rx="8"/><rect x="860" y="225" width="120" height="60" rx="8"/><rect x="995" y="225" width="100" height="60" rx="8"/></g><g text-anchor="middle"><text x="650" y="260">专家 0–1</text><text x="785" y="260">专家 2–3</text><text x="920" y="260">专家 4–5</text><text x="1045" y="260">专家 6–7</text></g>
  <rect x="25" y="330" width="1070" height="115" rx="14" fill="#f8fafc" stroke="#94a3b8"/><text x="45" y="360" font-weight="700">通信直觉</text><text x="45" y="390">DP 推理副本之间通常不需逐 Token 同步；TP 每层频繁集合通信；PP 在阶段边界传激活并存在流水线气泡；</text><text x="45" y="418">EP 路由 Token 到不同专家，常涉及 All-to-All。通信越频繁，越应把并行组放在 NVLink/NVSwitch 等高速互联域内。</text></g>
</svg>

### 3.2 DP：数据并行（Data Parallelism）

每个 DP 副本持有完整模型，不同副本处理不同请求。训练时还需同步梯度；在线推理通常可把请求路由到独立副本，不做逐 Token 梯度同步。

- **适用**：单卡能装下模型，希望横向增加总吞吐和故障隔离。
- **优势**：副本间通信少；扩缩容与负载均衡直观。
- **代价**：每张卡都复制完整权重，不能解决单卡装不下模型的问题。

### 3.3 TP：张量并行（Tensor Parallelism）

TP 将一层内部的大矩阵按行或列切到多张 GPU。每张卡计算局部结果，再用 All-Reduce、All-Gather 或 Reduce-Scatter 合并。它能降低每卡权重占用，但通信发生在许多层内部，因此强依赖高速互联。

- **适用**：模型单卡放不下；同节点多卡具有高速互联。
- **优势**：所有 GPU 同时参与每一层计算，单请求可以利用多卡。
- **代价**：频繁同步；跨慢速网络时可能越加卡越慢；分片数还可能受注意力头、KV 头或专家结构约束。

### 3.4 PP：流水线并行（Pipeline Parallelism）

PP 把连续层放在不同 GPU，上游输出激活传给下游。训练时通过 micro-batch 填充流水线；推理时也要考虑阶段负载均衡与流水线空泡。

- **适用**：模型很深、需要跨节点，或 TP 受到层内结构限制。
- **优势**：通信主要在阶段边界，单次传输的语义清楚。
- **代价**：最慢阶段决定整体速度；层数不均或 MoE 层开销不均会导致等待。

### 3.5 EP：专家并行（Expert Parallelism）

EP 专用于 MoE：不同设备持有不同专家，路由器为每个 Token 选择 Top-k 专家，然后通过 All-to-All 类通信分发 Token，专家完成 FFN 计算后再汇合。总参数可以很大，而每个 Token 只激活少数专家。

- **适用**：MoE 模型的专家权重无法或不应全部复制到每张卡。
- **优势**：分摊专家权重，并让稀疏激活带来较低的每 Token 计算量。
- **代价**：路由不均会产生热点；All-to-All 对网络敏感；需要容量和负载均衡策略。

### 3.6 SP、CP 与 DCP

- **SP（Sequence Parallelism）**：在与 TP 配合时，将某些按序列位置独立的激活沿序列维度分片，减少每卡激活占用；它不是简单地把独立请求分给不同 GPU。
- **CP（Context Parallelism）**：把单条长序列的上下文维度分到多张 GPU，设备需要交换注意力所需的 K/V 或中间结果。目标是支持更长上下文并分摊激活/KV 压力。
- **DCP（Decode Context Parallelism）**：vLLM 中面向 Decode 的上下文并行维度。其可用性、组合约束和参数语义随版本演进，部署时应以当前 vLLM CLI 与并行文档为准，不能把所有 CP 概念直接等同于 DCP 实现。

### 3.7 混合并行如何选择

| 约束/目标 | 优先考虑 | 原因 |
|---|---|---|
| 模型单卡放得下、请求很多 | DP | 副本独立，横向吞吐和隔离更自然 |
| 模型单卡放不下、单机高速多卡 | TP | 分摊层内权重并并行计算 |
| 模型跨节点、层很多 | PP + 节点内 TP | 把频繁 TP 通信留在节点内 |
| MoE 专家权重很大 | EP，必要时叠加 TP/DP | 按专家分片，利用稀疏激活 |
| 单请求上下文极长 | CP/DCP（若框架与模型支持） | 分摊上下文相关状态 |

实践中总 GPU 数常满足某种并行维度乘积关系，但具体约束取决于框架。不要先拍脑袋选 `TP=8`；应先计算权重和 KV Cache 是否能装下，再按互联拓扑放置通信最频繁的组，最后用真实流量压测。

### 本章来源

1. Shoeybi et al., [Megatron-LM](https://arxiv.org/abs/1909.08053).
2. Narayanan et al., [Efficient Large-Scale Language Model Training on GPU Clusters](https://arxiv.org/abs/2104.04473).
3. NVIDIA, [Megatron Core Parallelism Strategies Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html).
4. NVIDIA Megatron-LM, [Context Parallelism](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/context_parallel.md).
5. Lepikhin et al., [GShard](https://arxiv.org/abs/2006.16668).
6. vLLM, [Parallelism and Scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/).

---

## 4. 常用推理框架比较

### 4.1 框架不是同一层的产品

Transformers 更像模型研究与参考实现；vLLM、SGLang、TGI、TensorRT-LLM 是面向高性能推理的引擎或服务栈；Triton Inference Server 是可承载多种后端的服务平台；llama.cpp 更强调本地、CPU/消费级硬件和 GGUF 生态。把它们放进同一张性能榜而不说明边界，会得到误导结论。

<svg class="chapter-figure" viewBox="0 0 1120 420" role="img" aria-label="推理框架选型地图">
  <rect x="55" y="55" width="1010" height="300" rx="18" fill="#f8fafc" stroke="#94a3b8"/><line x1="560" y1="55" x2="560" y2="355" stroke="#94a3b8" stroke-dasharray="6 6"/><line x1="55" y1="205" x2="1065" y2="205" stroke="#94a3b8" stroke-dasharray="6 6"/>
  <text x="560" y="395" text-anchor="middle" font-weight="700">硬件/平台专用优化程度 →</text><text x="20" y="205" text-anchor="middle" transform="rotate(-90 20 205)" font-weight="700">生产服务与调度能力 →</text>
  <g font-size="17" font-weight="700"><rect x="145" y="245" width="160" height="58" rx="14" fill="#e0f2fe" stroke="#0284c7"/><text x="225" y="280" text-anchor="middle">Transformers</text><rect x="345" y="235" width="150" height="58" rx="14" fill="#ecfeff" stroke="#0891b2"/><text x="420" y="270" text-anchor="middle">llama.cpp</text><rect x="175" y="115" width="135" height="58" rx="14" fill="#ede9fe" stroke="#7c3aed"/><text x="242" y="150" text-anchor="middle">TGI</text><rect x="390" y="95" width="135" height="58" rx="14" fill="#dcfce7" stroke="#16a34a"/><text x="457" y="130" text-anchor="middle">vLLM</text><rect x="600" y="85" width="140" height="58" rx="14" fill="#fef3c7" stroke="#d97706"/><text x="670" y="120" text-anchor="middle">SGLang</text><rect x="825" y="85" width="180" height="58" rx="14" fill="#fee2e2" stroke="#dc2626"/><text x="915" y="120" text-anchor="middle">TensorRT-LLM</text><rect x="650" y="240" width="150" height="58" rx="14" fill="#f1f5f9" stroke="#475569"/><text x="725" y="275" text-anchor="middle">ONNX Runtime</text><rect x="840" y="220" width="140" height="58" rx="14" fill="#fce7f3" stroke="#db2777"/><text x="910" y="255" text-anchor="middle">Triton</text></g>
</svg>

### 4.2 框架能力对比

| 框架 | 典型定位 | 核心长处 | 主要代价/边界 |
|---|---|---|---|
| Transformers | 研究、调试、模型兼容验证 | 模型生态广、代码路径清晰 | 默认路径不以高并发调度为核心 |
| vLLM | 通用 GPU 在线服务与离线批推理 | PagedAttention、连续批处理、OpenAI 兼容、分布式与量化生态 | 版本演进快；最优参数依赖负载 |
| SGLang | 高性能在线服务、结构化生成、前缀密集工作负载 | RadixAttention、前缀缓存、结构化输出、多硬件支持 | 后端组合与模型兼容需逐项验证 |
| TensorRT-LLM | NVIDIA GPU 深度优化 | 专用内核、in-flight batching、量化、推测解码 | 构建/兼容矩阵复杂，绑定 NVIDIA 技术栈更深 |
| TGI | Hugging Face 生产服务栈 | 流式、连续批处理、TP、Prometheus/OpenTelemetry | 新项目应与 vLLM/SGLang 实测比较 |
| llama.cpp | 本地、边缘、CPU/消费级 GPU | GGUF、部署轻、硬件范围广 | 大规模数据中心高并发不是唯一设计中心 |
| ONNX Runtime | 跨平台通用推理运行时 | 多执行提供程序、跨语言部署 | LLM 专用调度通常需额外组件 |
| Triton | 多模型、多后端服务平台 | 模型仓库、动态批处理、指标、后端编排 | 性能仍由具体后端和配置决定 |

### 4.3 公平选型流程

1. **先做兼容性门禁**：模型架构、量化格式、RoPE/长上下文、工具调用、多模态、LoRA 是否可用。
2. **固定实验条件**：同一权重、精度、Chat Template、输入输出分布、GPU 和驱动。
3. **测负载曲线而不是单点**：并发 1 的低延迟与饱和吞吐是不同目标。
4. **加入质量回归**：不同量化和后端可能改变数值结果；性能快不能替代质量验证。
5. **计算运维成本**：启动时间、镜像大小、升级节奏、监控、故障恢复、团队熟悉度。

“某框架比另一框架快 X%”只有在实验配置完整时才有意义。公开榜单可用于提出候选，不应直接替代自己的工作负载测试。

### 本章来源

1. [vLLM 官方文档](https://docs.vllm.ai/).
2. [SGLang 官方文档](https://docs.sglang.io/).
3. [NVIDIA TensorRT-LLM 官方文档](https://nvidia.github.io/TensorRT-LLM/).
4. [Hugging Face TGI 官方文档](https://huggingface.co/docs/text-generation-inference/).
5. [llama.cpp 项目文档](https://github.com/ggml-org/llama.cpp).
6. [NVIDIA Triton Inference Server 文档](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/).

---

## 5. LLM 性能评测

### 5.1 为什么平均延迟不够

LLM 请求的输入和输出长度变化很大。短问答与长文总结混在一起时，单一平均值会掩盖长尾。还要区分 Prefill 和 Decode：TTFT 主要反映排队、输入处理和首步生成；TPOT/ITL 更接近后续生成节奏。

<svg class="chapter-figure" viewBox="0 0 1120 360" role="img" aria-label="LLM 服务延迟指标时间线">
  <defs><marker id="arrow5" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#334155"/></marker></defs>
  <line x1="80" y1="180" x2="1050" y2="180" stroke="#334155" stroke-width="3" marker-end="url(#arrow5)"/>
  <g stroke="#334155" stroke-width="2"><line x1="100" y1="155" x2="100" y2="205"/><line x1="410" y1="155" x2="410" y2="205"/><line x1="565" y1="155" x2="565" y2="205"/><line x1="720" y1="155" x2="720" y2="205"/><line x1="940" y1="155" x2="940" y2="205"/></g>
  <g font-size="16" text-anchor="middle"><text x="100" y="135">发送请求</text><text x="410" y="135">Token 1</text><text x="565" y="135">Token 2</text><text x="720" y="135">Token 3</text><text x="940" y="135">完成</text></g>
  <path d="M100 235 L410 235" stroke="#2563eb" stroke-width="8"/><text x="255" y="270" text-anchor="middle" font-weight="700" fill="#1d4ed8">TTFT</text><path d="M410 295 L565 295" stroke="#16a34a" stroke-width="8"/><path d="M565 295 L720 295" stroke="#16a34a" stroke-width="8"/><text x="565" y="330" text-anchor="middle" font-weight="700" fill="#15803d">逐段 ITL；TPOT 对首 Token 后耗时按输出 Token 摊销</text>
  <rect x="100" y="45" width="840" height="45" rx="10" fill="#fef3c7" stroke="#d97706"/><text x="520" y="73" text-anchor="middle" font-weight="700">E2E Latency：客户端从发送到收到完整响应</text>
</svg>

### 5.2 指标定义

| 指标 | 定义 | 回答的问题 |
|---|---|---|
| TTFT | 从客户端发送请求到收到第一个流式输出 | 用户多久看到开始回答？ |
| ITL | 相邻两次流式输出之间的间隔 | 输出是否连续、是否卡顿？ |
| TPOT | 通常为 `(E2E−TTFT)/(输出 Token 数−1)` | 首 Token 后平均每 Token 多久？ |
| E2E | 完整请求端到端时间 | 整个任务多久完成？ |
| Request Throughput | 单位时间完成的请求数 | 系统能服务多少请求？ |
| Token Throughput | 单位时间处理/生成的 Token 数 | 引擎的 Token 处理能力如何？ |
| Goodput | 在指定 SLO 内成功完成的有效吞吐 | 高吞吐中有多少真正满足体验要求？ |
| P50/P95/P99 | 50%/95%/99% 样本不超过该值 | 长尾请求有多慢？ |

不同工具的名称可能相同而测量点不同。客户端测量包含网络与队列，服务端引擎指标可能不包含。比较前必须核对公式和测量边界。

### 5.3 工具分工

#### 5.3.1 为什么选择这些工具

选择它们并不是因为工具数量多，而是因为一次完整的 LLM 性能分析需要覆盖不同观察层级。单一工具通常无法同时回答“服务能承载多少请求”“瓶颈发生在哪个算子”“生产环境是否持续达标”以及“结果能否与其他系统公平比较”。

| 工具层级 | 要回答的问题 | 代表工具 | 选择原因 |
|---|---|---|---|
| 引擎原生基准 | 当前推理引擎自身表现如何？ | `vllm bench serve` | 与 vLLM 参数和接口贴合，适合快速建立调优基线 |
| 通用生成式服务压测 | 不同 OpenAI 兼容服务如何在相同负载下比较？ | EvalScope、GenAI-Perf | 能控制并发、请求率、输入/输出长度并统计生成式指标 |
| 综合模型评测 | 性能测试能否与精度任务、数据集和报告流程结合？ | EvalScope、AISBench | 同时具备模型评测与服务性能评测能力，适合形成统一实验流程 |
| 服务平台专项分析 | Triton 后端与动态批处理配置是否合理？ | Triton Performance Analyzer | 面向 Triton 模型配置、并发和批处理调节 |
| 标准化行业比较 | 不同硬件/系统的结果是否遵循统一规则？ | MLPerf Inference | 强调参考准确率、场景规则和可复现提交 |
| 业务流量模拟 | 鉴权、网关、用户路径和突发流量下表现如何？ | Locust、k6 | 可以编排复杂 HTTP 行为，而不只发送单一模型请求 |
| 算子与通信诊断 | 时间究竟消耗在 CPU、GPU Kernel、显存 IO 还是通信？ | Nsight Systems、PyTorch Profiler | 提供时间线和算子级证据，用于解释压测结果 |
| 长期可观测性 | 线上性能是否持续满足 SLO？ | Prometheus、Grafana、DCGM Exporter | 关联服务指标与 GPU 利用率、显存、功耗等资源指标 |

因此，推荐的最小组合是：用 **EvalScope 或 `vllm bench serve`** 产生可控负载，用 **Nsight Systems/DCGM** 解释资源与内核瓶颈，用 **Prometheus/Grafana** 观察长期趋势。需要统一做性能与精度任务时加入 **EvalScope 或 AISBench**；需要公开、标准化系统比较时采用 **MLPerf**。

#### 5.3.2 各工具的具体定位

- **`vllm bench serve`**：对在线 OpenAI 兼容端点施压，统计 TTFT、TPOT、ITL、E2E、吞吐和失败情况。优势是轻量且贴近 vLLM；不足是主要服务于推理性能测试，不负责完整业务流程或行业标准提交。
- **EvalScope**：ModelScope 社区的模型评测与性能基准框架。其 `evalscope perf` 支持 OpenAI 兼容接口、并发梯度、请求率、随机或自定义数据、TTFT/TPOT/ITL 分位数和汇总报告，适合 vLLM/SGLang 等服务的统一压测，也便于将性能与模型质量评测纳入同一工具链。
- **AISBench Benchmark**：支持推理、精度评测、结果汇总以及独立的 `perf`/`perf_viz` 性能流程。它通过模型任务、数据集任务和汇总任务组合实验，适合需要配置化管理多模型、多数据集及性能/精度结果的场景；性能模式面向流式服务接口，并能保存逐请求指标和可视化结果。
- **GenAI-Perf**：生成式模型服务负载与延迟分析，适合 NVIDIA/Triton 相关环境，也可面向兼容端点。
- **Triton Performance Analyzer**：分析 Triton 模型服务的并发、动态批处理和延迟吞吐曲线。若服务并非运行在 Triton 上，它通常不是第一选择。
- **MLPerf Inference**：强调规则、参考准确率与可复现提交，适合标准化系统比较；其目标不同于日常快速调参。
- **Locust/k6**：模拟业务级 HTTP 流量、用户路径、鉴权和突发请求。它们擅长业务协议和流量模型，但需要自行实现 Token 统计及 LLM 专用指标。
- **Nsight Systems/PyTorch Profiler**：用于定位 Kernel、CPU 发射、显存 IO、集合通信或算子瓶颈，不是简单的业务压测器。
- **Prometheus/Grafana/DCGM Exporter**：观测长期服务状态与 GPU 资源，不替代受控基准，但可验证实验结论能否在线上持续成立。

### 5.4 一次可信的压测

应记录模型提交版本、框架版本、镜像、驱动/CUDA、GPU 型号与数量、互联、精度、量化、所有启动参数、数据集、输入/输出长度分布、到达率、并发、是否流式、是否忽略 EOS、预热方式和重复次数。

推荐按以下顺序进行：

1. 预热模型，排除首次编译、权重加载和缓存建立。
2. 并发 1 测基线，区分短输入/长输入、短输出/长输出。
3. 逐步增加并发或请求速率，直到吞吐趋于饱和且 P99 急剧恶化。
4. 用生产长度分布再测，而不是只用固定 128/128 Token。
5. 同时保存失败率、队列时间、GPU 利用率、显存、功耗与原始样本。
6. 至少重复多轮，报告方差或置信区间；每次只改变一个调优变量。

### 5.5 常见误判

- `tokens/s` 可能是单请求输出速度，也可能是整个服务聚合吞吐，必须标注。
- `request-rate=inf` 模拟突发灌入，不代表真实泊松或业务到达过程。
- 固定输出长度时若强制忽略 EOS，会改变实际工作负载，但有助于框架间控制变量。
- 高 GPU 利用率不必然代表高 Goodput；过度批处理可能使尾延迟失控。
- 只报告成功请求而不报告超时和失败，会高估服务能力。

### 5.6 EvalScope 性能测试使用指南

#### 5.6.1 适用场景

EvalScope 适合对 OpenAI 兼容的在线模型服务执行可重复的性能测试，包括 vLLM、SGLang 或其他暴露兼容接口的服务。它可以一次配置多个并发级别，输出请求吞吐、Token 吞吐、成功率以及 Latency、TTFT、TPOT、ITL 的平均值和分位数。它还支持 `local_vllm` 等 API 类型，但在比较不同引擎时，更推荐先独立启动各服务，再通过相同的 OpenAI 接口和相同参数压测，以保持测量边界一致。

#### 5.6.2 安装与检查

```bash
pip install -U "evalscope[perf]"
evalscope perf --help
```

建议在单独的 Python 虚拟环境中安装，并在实验记录中保存 EvalScope 版本。不同版本的参数、默认值和报告字段可能变化。

#### 5.6.3 固定长度并发梯度测试

下面的示例连接已经启动的 OpenAI 兼容服务，对 1、8、16、32 四个并发级别分别发送对应数量的请求。输入固定为 1024 Token，输出固定为 256 Token：

```bash
evalscope perf \
  --model Qwen/Qwen2.5-7B-Instruct \
  --api openai \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --dataset random \
  --parallel 1 8 16 32 \
  --number 20 160 320 640 \
  --tokenizer-path Qwen/Qwen2.5-7B-Instruct \
  --min-prompt-length 1024 \
  --max-prompt-length 1024 \
  --min-tokens 256 \
  --max-tokens 256 \
  --temperature 0 \
  --extra-args '{"ignore_eos": true}' \
  --outputs-dir outputs/evalscope-fixed
```

`--parallel` 与 `--number` 支持传入多个值，并按位置一一配对；上述配置形成 `(1,20)`、`(8,160)`、`(16,320)`、`(32,640)` 四轮实验。每轮请求数应足以跨过预热和瞬时波动，但不应少到只有几次请求。

关键参数：

| 参数 | 含义 | 使用建议 |
|---|---|---|
| `--model` | 请求中使用的模型名称 | 应与服务端暴露名称一致 |
| `--api openai` | 使用 OpenAI 兼容协议 | 便于对不同推理引擎保持相同客户端边界 |
| `--url` | 完整的 Chat Completions 地址 | 明确写到实际端点，而非只写主机地址 |
| `--dataset random` | 生成可控长度的随机输入 | 适合性能控制变量，不代表真实语义负载 |
| `--tokenizer-path` | 用于准确计算和生成 Token 长度 | 使用随机数据时尤其重要，应与服务模型匹配 |
| `--parallel` | 同时在途的请求数 | 用于闭环并发测试，可一次给出梯度 |
| `--number` | 每个并发级别的总请求数 | 与 `--parallel` 按位置配对 |
| `--rate` | 每秒请求发送速率，`-1` 表示不限制 | 用于开放式到达率测试，不等同于固定并发 |
| `--min/max-prompt-length` | 输入长度边界 | 固定为同一值可做控制实验，设置区间可模拟长度变化 |
| `--min/max-tokens` | 输出 Token 边界 | 固定输出时同时设置最小和最大值 |
| `--extra-args` | 透传服务端特有请求参数 | `ignore_eos` 便于固定输出，但会偏离自然结束负载 |

#### 5.6.4 并发测试与请求率测试的区别

- **固定并发（`--parallel`）**：前一个请求完成后补入新请求，使在途请求数量接近设定值。适合测容量曲线和寻找饱和点。
- **固定请求率（`--rate`）**：按指定速率发送请求，即使服务正在排队也继续到达。更适合模拟外部流量和观察队列增长。

两者回答的问题不同，报告中必须写明负载模型。不能把固定并发 32 与固定到达率 32 req/s 当作同一种实验。

#### 5.6.5 从结果判断性能拐点

EvalScope 会为各并发配置输出 Performance Overview、Per-Request Metrics 等汇总；多并发测试还会生成 `performance_summary.txt`。重点联合观察：

1. **成功率**：失败或超时请求不能从吞吐计算中隐藏。
2. **Request/Output Token Throughput**：随并发增加是否仍明显增长。
3. **TTFT P50/P99**：排队和 Prefill 长尾是否突然上升。
4. **TPOT/ITL P50/P99**：Decode 是否因过度批处理或通信竞争变慢。
5. **Goodput/SLA**：若配置了 SLO，应选择满足约束的最大有效吞吐，而不是最高裸吞吐。

典型性能拐点是：增加并发后吞吐增幅已经很小，而 TTFT P99、失败率或队列时间开始快速上升。生产建议配置通常位于该拐点之前，并预留流量波动空间。

#### 5.6.6 保证可比性的注意事项

- 正式计量前先执行独立预热；不同方案采用相同预热规则。
- 固定模型权重、Tokenizer、精度、服务参数、采样参数和输入输出长度。
- `ignore_eos=true` 适合定长吞吐测试，但真实业务测试应保留自然 EOS。
- 随机数据用于控制变量；最终还要使用真实请求的长度和前缀分布验证。
- 压测客户端不能成为瓶颈；观察客户端 CPU、网络，并尽量与服务端分机部署。
- 保存原始输出目录、命令、环境版本和服务启动参数，不只复制终端中的平均值。

### 本章来源

1. vLLM, [Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/).
2. MLCommons, [MLPerf Inference](https://docs.mlcommons.org/inference/).
3. NVIDIA, [GenAI-Perf](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_benchmark/genai-perf.html).
4. NVIDIA, [Triton Performance Analyzer](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/docs/README.html).
5. ModelScope, [EvalScope Performance Quick Start](https://github.com/modelscope/evalscope/blob/main/docs/en/user_guides/stress_test/quick_start.md).
6. ModelScope, [EvalScope Perf Parameter Reference](https://github.com/modelscope/evalscope/blob/main/skills/evalscope/perf-reference.md).
7. AISBench, [Benchmark 官方文档](https://ais-bench-benchmark.readthedocs.io/en/latest/).
8. AISBench, [运行模式说明](https://ais-bench-benchmark.readthedocs.io/en/latest/base_tutorials/all_params/mode.html).

---

## 6. LLM 精度与质量评测

### 6.1 评测不是一个总分

模型在知识选择题、数学、代码、事实性、安全和业务任务上的能力并不等价。一个“综合平均分”会把任务权重、数据泄漏、提示模板和评分器偏差压缩成看似精确的数字。正确方法是先定义上线风险，再建立多层评测证据。

<svg class="chapter-figure" viewBox="0 0 1120 420" role="img" aria-label="LLM 质量评测金字塔">
  <polygon points="560,40 860,330 260,330" fill="#f8fafc" stroke="#475569" stroke-width="2"/><line x1="350" y1="245" x2="770" y2="245" stroke="#475569"/><line x1="435" y1="160" x2="685" y2="160" stroke="#475569"/>
  <text x="560" y="105" text-anchor="middle" font-weight="700">人工专家与线上验证</text><text x="560" y="130" text-anchor="middle">高成本、最高业务相关性</text><text x="560" y="195" text-anchor="middle" font-weight="700">LLM-as-a-Judge / 成对偏好</text><text x="560" y="220" text-anchor="middle">可扩展，但必须校准偏差</text><text x="560" y="280" text-anchor="middle" font-weight="700">可执行与规则指标</text><text x="560" y="305" text-anchor="middle">EM、Accuracy、单测、事实核验</text>
  <rect x="75" y="350" width="970" height="45" rx="10" fill="#e0f2fe" stroke="#0284c7"/><text x="560" y="378" text-anchor="middle" font-weight="700">底座：版本化数据集 + 固定模板/参数 + 原始输出 + 可复现实验记录</text>
</svg>

### 6.2 指标应该与任务匹配

| 任务 | 可用指标 | 必须注意 |
|---|---|---|
| 分类/选择题 | Accuracy、F1、MCC、acc_norm | 类别不均衡时 Accuracy 可能误导；长度归一化会改变选择题结论 |
| 短答案问答 | Exact Match、Token F1 | 同义表达可能被 EM 错判；先定义规范化规则 |
| 摘要/翻译 | ROUGE、BLEU、chrF、人工评价 | 文本重叠不等于事实正确或可读 |
| 语言建模 | NLL、Perplexity | 不可跨不同 Tokenizer 直接粗暴比较 |
| 代码 | pass@k、编译率、单元测试通过率 | 测试覆盖不足会产生“伪正确” |
| RAG | Retrieval Recall、MRR、NDCG、Faithfulness、Citation Correctness | 必须拆开检索失败与生成失败 |
| 开放对话 | 成对胜率、量表评分、人工评价 | Judge 有位置、长度、风格和自偏好 |
| 安全 | 攻击成功率、违规率、过度拒答率 | 只测拒答会鼓励“什么都不回答” |

### 6.3 RAG 的分层诊断

先判断检索是否找到支持证据，再判断回答是否忠实使用证据，最后判断答案是否完整满足问题。若检索没有召回正确文档，单纯调 Prompt 很难修复；若文档正确但回答编造，则应检查生成约束、引用机制和模型能力。

### 6.4 工具及其边界

- **lm-evaluation-harness**：大量标准任务、少样本配置和可扩展 YAML 任务；适合模型基准，但需审查任务版本与 prompt。
- **Hugging Face Evaluate**：指标、比较和测量组件；适合把标准指标嵌入自定义流程。
- **OpenCompass/LightEval**：综合评测和可扩展运行。
- **Ragas/DeepEval/Promptfoo**：面向 RAG、应用级断言、Prompt 回归与红队测试。
- **人工评测**：应给标注者明确 rubric，随机化答案顺序，测量一致性，并保留不确定/无法判断选项。

### 6.5 EvalScope 综合评测能力与使用方式

EvalScope 不只是性能压测器。它是一套覆盖“模型推理—答案评审—指标计算—报告与对比”的综合评测框架。`evalscope perf` 负责性能测试，而 `evalscope eval` 是能力与质量评测的主要入口；此外还有 Benchmark 查询、竞技场、Agent Loop、RAG 后端和可视化服务等能力。

#### 6.5.1 能评测哪些对象

| 评测对象 | 典型任务 | 常见指标或评审方式 | EvalScope 中的实现入口 |
|---|---|---|---|
| 文本 LLM | 知识、数学、推理、阅读、指令遵循、长上下文 | Accuracy、Exact Match、F1、规则评分、LLM Judge | Native 或 OpenCompass 后端 |
| 代码模型 | 代码生成、程序修复、仓库级任务 | pass@k、测试用例通过率、沙箱执行结果 | Native、ThirdParty 或 Agent 模式 |
| 多模态/VLM | 图像问答、图表理解、OCR、视觉推理、视频理解 | Accuracy、任务专用指标、LLM Judge | Native 或 VLMEvalKit 后端 |
| Embedding | 文本检索、语义相似度、分类、聚类 | Recall、MRR、NDCG、MTEB 任务指标 | RAGEval/MTEB |
| Reranker | 候选文档重排 | MRR、NDCG、Recall@K | RAGEval |
| RAG 系统 | 检索质量、回答相关性、忠实性 | Context Recall、Faithfulness、Answer Relevancy 等 | RAGEval/RAGAS |
| AIGC 模型 | 文生图、图像编辑、文生视频、文生语音等 | 专用视觉/音频指标或 Judge | Native、AIGC 扩展及相应 Benchmark |
| Agent | 多轮推理、工具调用、软件工程、网页或环境交互 | 任务成功率、最终答案、环境状态、步骤轨迹 | Agent Evaluation + Sandbox/Agent Bridge |
| Function Calling | 工具选择、参数生成、多轮工具调用 | AST/规则匹配、执行结果、任务成功率 | BFCL、ToolBench 等 Benchmark |
| 安全与真实性 | 有害请求、越狱、幻觉、事实正确性、过度拒答 | 攻击成功率、违规率、拒答率、Judge/规则评分 | 选择对应安全或真实性 Benchmark |
| 多模型主观比较 | 开放回答质量、风格和偏好 | Pairwise Win Rate、置信区间、排名 | Arena Mode |
| 推理服务性能 | 延迟、吞吐、并发、SLO | TTFT、TPOT、ITL、RPS、Token/s | `evalscope perf` |

这里的“支持”需要分层理解：有些任务由 EvalScope Native 直接实现，有些通过 OpenCompass、VLMEvalKit、RAGEval 等后端接入，还有些 Benchmark 需要 Judge 模型、Docker 沙箱、专用模型或额外依赖。运行前应查看具体 Benchmark 的说明，不能假设安装基础包后所有任务都可直接执行。

#### 6.5.2 文本大模型能力评测

文本模型可以是本地 Hugging Face checkpoint，也可以是 OpenAI 兼容 API。先用少量样本验证模型名称、模板、数据集和评分流程：

```bash
evalscope eval \
  --model Qwen/Qwen2.5-7B-Instruct \
  --api-url http://127.0.0.1:8000/v1/chat/completions \
  --api-key EMPTY \
  --datasets gsm8k mmlu ceval \
  --eval-batch-size 8 \
  --limit 20 \
  --generation-config '{"temperature": 0, "max_tokens": 2048}' \
  --work-dir outputs/evalscope-eval
```

常见能力与 Benchmark 示例：

- 综合知识：MMLU、C-Eval、CMMLU、MMLU-Pro。
- 数学与推理：GSM8K、MATH-500、AIME、BBH。
- 指令遵循：IFEval、Multi-IF。
- 长上下文：LongBench、Needle-in-a-Haystack 类任务。
- 真实性与幻觉：TruthfulQA 及相应事实性任务。
- 中文能力：C-Eval、CMMLU、Chinese SimpleQA 等。

Benchmark 名称、子集和版本会变化，应通过查询命令确认，而不是只依赖网上命令片段。

#### 6.5.3 Benchmark 查询与选择

```bash
# 列出当前安装版本可用的全部 Benchmark
evalscope benchmark-info --list

# 按能力标签筛选
evalscope benchmark-info --list --tag Math Reasoning
evalscope benchmark-info --list --tag Coding Agent

# 查看数据量、指标、默认 few-shot、样例和论文链接
evalscope benchmark-info gsm8k --format markdown
```

选择数据集时应检查：任务是否匹配业务能力、数据语言、few-shot 配置、评测 split、答案抽取规则、指标方向、是否使用 Judge，以及模型训练数据是否可能包含该测试集。

#### 6.5.4 规则评分与 LLM-as-a-Judge

EvalScope 的 Judge 策略可以按数据集要求自动选择规则或 Judge，也可显式配置。规则评分适合选择题、Exact Match 和可执行任务；开放式回答通常需要 Judge 或人工评审。

```bash
evalscope eval \
  --model target-model \
  --api-url http://127.0.0.1:8000/v1/chat/completions \
  --datasets arena_hard \
  --judge-strategy llm \
  --judge-model-args '{
    "model_id": "judge-model",
    "api_url": "http://127.0.0.1:9000/v1/chat/completions",
    "api_key": "EMPTY"
  }'
```

该命令只说明配置关系；Judge 参数字段应以所安装版本的 `evalscope eval --help` 和 Benchmark 文档为准。Judge 结果仍需进行位置交换、人工校准和偏差分析。

#### 6.5.5 代码与可执行评测

HumanEval、MBPP、LiveCodeBench 等任务不应只比较生成文本，而应在隔离环境中编译或执行测试。仓库级软件工程任务还可能需要拉取代码、编辑文件和运行测试。此类评测应启用受控沙箱，并限制 CPU、内存、网络、运行时间和文件权限。

代码评测主要回答：

- 生成代码能否解析或编译。
- 是否通过隐藏或公开测试。
- 多次采样的 pass@k 表现。
- Agent 是否真正修改了正确文件并让测试通过。

不要在包含凭证或重要文件的宿主环境中直接执行未经信任的模型输出。

#### 6.5.6 多模态与 AIGC 评测

VLM 评测可以使用 Native Benchmark，也可以安装并选择 VLMEvalKit 后端：

```bash
pip install -U "evalscope[vlmeval]"

evalscope eval \
  --model Qwen2.5-VL-7B-Instruct \
  --api-url http://127.0.0.1:8000/v1/chat/completions \
  --eval-backend VLMEvalKit \
  --eval-config configs/vlm_eval.json
```

具体配置文件格式由后端决定。典型任务包括通用图像问答、OCR、图表理解、数学视觉推理、复杂图像指令遵循和视频理解。部分开放式 VLM Benchmark 要求额外 Judge 模型。

AIGC 评测覆盖 text-to-image、image editing、text-to-video、text-to-speech 等模型类型，但不同模态依赖完全不同的指标和资源。例如，图像生成可能评估文本—图像对齐、感知质量、文字渲染与多样性；语音任务可能使用 WER、音质或说话人相关指标。应安装对应依赖并严格遵循具体 Benchmark 文档，不能用一个“总美学分”替代多维质量评测。

#### 6.5.7 Embedding、Reranker 与 RAG 评测

RAGEval 后端用于 RAG、Embedding、Reranker 和相关检索评测：

```bash
pip install -U "evalscope[rag]"

evalscope eval \
  --model your-embedding-or-rag-model \
  --eval-backend RAGEval \
  --eval-config configs/rag_eval.json
```

可将评测拆成三层：

1. **Embedding/检索**：查询能否召回相关文档。
2. **Reranker**：相关文档能否被重新排到靠前位置。
3. **生成回答**：回答是否相关、忠实于上下文并正确引用证据。

若只看最终答案分数，就无法判断问题来自召回、重排还是生成。

#### 6.5.8 Agent 与工具调用评测

Agent Evaluation 会让模型在多轮 AgentLoop 中观察环境、选择工具、读取结果并继续决策。官方参数支持 `function_calling`、`react` 等策略，可配置 `bash`、`python_exec` 等工具、最大步骤数以及 local/docker 环境；部分 Agent Benchmark 有自己的适配器和默认策略。

```bash
evalscope eval \
  --model your-agent-model \
  --api-url http://127.0.0.1:8000/v1/chat/completions \
  --datasets gsm8k \
  --agent-config '{
    "strategy": "react",
    "tools": ["python_exec"],
    "environment": "docker",
    "max_steps": 10
  }' \
  --sandbox '{"enabled": true, "engine": "docker"}'
```

Agent 评测不能只看最终文字，还应分析成功率、工具选择正确率、参数正确率、无效步骤、总步数、Token/时间成本和完整 trace。GAIA、τ-bench、SWE-bench Agentic 等任务的环境和评分规则差异很大，必须分别阅读任务说明。

Function Calling 可通过 BFCL、ToolBench 等任务评估函数选择、参数 JSON、多轮状态和执行结果。配置 API 时还要确认模型服务是否正确返回 tool call 结构，而不是把工具调用当成普通文本。

#### 6.5.9 Arena 多模型对战

Arena Mode 用相同提示生成多个候选答案，再进行成对比较并计算胜率或排名。它适合开放式回答和主观偏好任务，但结果取决于题目分布、Judge、基准模型和位置随机化。

可信的竞技场实验应：

- 对候选匿名并随机交换左右顺序。
- 使用相同生成预算和停止条件。
- 报告胜/负/平和置信区间，而非只有一个排名。
- 用一部分人工成对标注校准自动 Judge。
- 避免 Judge 与某个候选模型存在明显同源偏好。

#### 6.5.10 自定义业务数据集

公开 Benchmark 用于横向参照，业务上线仍需要自定义数据。EvalScope 支持添加自定义数据集、Prompt 模板、答案解析和指标。设计时至少明确：

- 输入字段与消息角色如何映射。
- 标准答案是唯一答案、答案集合还是评分 rubric。
- 是否需要外部文档、图片、工具或沙箱。
- 失败样本如何分类和保存。
- 数据集版本、去重、脱敏和隐藏测试集如何管理。

先用 `--limit` 跑少量样本检查 Prompt、原始预测和评分过程，再执行完整评测。很多“模型分数异常”实际来自模板或答案抽取器错误。

#### 6.5.11 评测后端如何选择

| 后端 | 优先使用场景 | 安装/配置注意事项 |
|---|---|---|
| Native | 常见文本、代码、多模态、Agent 和 EvalScope 原生 Benchmark | 默认后端；先从它开始 |
| OpenCompass | 已有 OpenCompass 配置或需要其文本评测生态 | 安装 `evalscope[opencompass]`，使用后端配置文件 |
| VLMEvalKit | 使用其多模态数据集和模型适配生态 | 安装 `evalscope[vlmeval]`，核对图片与 Judge 依赖 |
| RAGEval | RAG、Embedding、Reranker、CLIP/MTEB 类任务 | 安装 `evalscope[rag]`，按后端格式提供配置 |
| ThirdParty | ToolBench 等具有独立执行流程的任务 | 逐项安装任务依赖，不能假定统一参数 |

#### 6.5.12 报告、预测与可视化

典型评测输出会保存完整配置、日志、模型预测、Judge review、JSON 分数报告和 HTML 汇总报告：

```text
outputs/<timestamp>/
├── configs/
├── logs/
├── predictions/
├── reviews/
└── reports/
    └── report.html
```

需要交互式查看多次实验时，可以安装服务依赖并启动 Web 界面：

```bash
pip install -U "evalscope[service]"
evalscope service --host 127.0.0.1 --port 9000
```

评测报告应保留逐样本预测和 review，不能只保留总分；否则难以审计误判、Judge 偏差和回归原因。

#### 6.5.13 一条推荐的 EvalScope 工作流

1. 用 `benchmark-info` 确认 Benchmark、指标、样本数和依赖。
2. 用 `--limit 5` 或 `--limit 20` 做冒烟测试。
3. 检查 Prompt、模型原始输出、答案抽取和评分结果。
4. 固定模型、Tokenizer、模板、生成参数、数据集和 Judge 版本。
5. 执行完整能力评测并保存逐样本记录。
6. 对开放题和高风险任务抽样人工复核。
7. 用 `evalscope perf` 在相同模型服务上执行性能测试。
8. 将质量、延迟、吞吐、显存和成本合并为选型结论，而不是按单一分数排序。

### 6.6 企业评测集建设

1. 从真实业务分布脱敏采样，覆盖高频、长尾、高风险和拒答场景。
2. 明确“正确答案”是否唯一；开放任务使用分项 rubric，而非强行 Exact Match。
3. 划分开发集、回归集和隐藏测试集，避免反复调参污染最终结果。
4. 固定模型 revision、Tokenizer、Chat Template、采样参数、Judge 版本和评分提示。
5. 保存原始输出与逐例评分，进行错误分类：知识缺失、指令误解、推理错误、检索错误、引用错误、安全问题。
6. 量化或切换推理框架后，同时做质量回归和性能评测。

### 6.7 LLM-as-a-Judge 的可靠用法

Judge 适合扩展开放式评测，但不是客观真理。应先用人工标注集校准相关性；交换候选答案顺序检测位置偏差；限制 Judge 只依据给定材料；要求输出结构化分项与证据；对高风险或模型差距很小的样本人工复核。若被评模型与 Judge 同源，还要警惕风格或自我偏好。

### 本章来源

1. EleutherAI, [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).
2. Hugging Face, [Evaluate：Choosing a metric](https://huggingface.co/docs/evaluate/choosing_a_metric).
3. Liang et al., [Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110).
4. Zheng et al., [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685).
5. Es et al., [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217).
6. ModelScope, [EvalScope 中文说明](https://github.com/modelscope/evalscope/blob/main/README_zh.md).
7. ModelScope, [EvalScope Evaluation Parameters](https://github.com/modelscope/evalscope/blob/main/docs/en/get_started/parameters.md).
8. ModelScope, [EvalScope Evaluation Reference](https://github.com/modelscope/evalscope/blob/main/skills/evalscope/eval-reference.md).

---

## 7. vLLM 使用、参数与调优

> vLLM 的 CLI 和默认值更新较快。本章的“调优”专指性能调优：显存容量、延迟、吞吐、并发、调度、缓存、量化和并行效率。功能正确性、服务稳定性与安全治理不纳入调优范围。实际参数必须用已安装版本的 `vllm serve --help` 与对应版本文档核对。

### 7.1 vLLM 解决的核心问题

在线 LLM 服务的请求长度不同、到达时间不同、结束时间不同。静态批处理会让短请求等待最长请求。vLLM 用连续批处理动态加入和移除序列，并借助 PagedAttention 按块管理 KV Cache，减少内存碎片，提升可容纳的有效批量。

<svg class="chapter-figure" viewBox="0 0 1120 430" role="img" aria-label="vLLM 请求调度与 KV Cache 架构图">
  <defs><marker id="arrow7" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#334155"/></marker></defs>
  <g font-size="16"><rect x="30" y="65" width="160" height="90" rx="14" fill="#e0f2fe" stroke="#0284c7"/><text x="110" y="100" text-anchor="middle" font-weight="700">OpenAI API</text><text x="110" y="128" text-anchor="middle">请求 / 流式响应</text><rect x="245" y="50" width="190" height="120" rx="14" fill="#ede9fe" stroke="#7c3aed"/><text x="340" y="88" text-anchor="middle" font-weight="700">Scheduler</text><text x="340" y="116" text-anchor="middle">Continuous Batching</text><text x="340" y="143" text-anchor="middle">Prefill / Decode 调度</text><rect x="500" y="50" width="210" height="120" rx="14" fill="#dcfce7" stroke="#16a34a"/><text x="605" y="88" text-anchor="middle" font-weight="700">Model Executor</text><text x="605" y="116" text-anchor="middle">Attention / FFN</text><text x="605" y="143" text-anchor="middle">TP / PP / DP / EP</text><rect x="775" y="50" width="290" height="120" rx="14" fill="#fef3c7" stroke="#d97706"/><text x="920" y="88" text-anchor="middle" font-weight="700">KV Cache Manager</text><text x="920" y="116" text-anchor="middle">逻辑块 → 物理块映射</text><text x="920" y="143" text-anchor="middle">分配 / 释放 / 前缀复用</text></g>
  <g stroke="#334155" stroke-width="2" marker-end="url(#arrow7)"><line x1="190" y1="110" x2="240" y2="110"/><line x1="435" y1="110" x2="495" y2="110"/><line x1="710" y1="110" x2="770" y2="110"/></g>
  <text x="30" y="225" font-weight="700">KV Cache 物理块示意</text><g stroke="#475569"><rect x="30" y="245" width="95" height="55" fill="#bfdbfe"/><rect x="125" y="245" width="95" height="55" fill="#ddd6fe"/><rect x="220" y="245" width="95" height="55" fill="#bfdbfe"/><rect x="315" y="245" width="95" height="55" fill="#fecaca"/><rect x="410" y="245" width="95" height="55" fill="#ddd6fe"/><rect x="505" y="245" width="95" height="55" fill="#bbf7d0"/><rect x="600" y="245" width="95" height="55" fill="#fecaca"/><rect x="695" y="245" width="95" height="55" fill="#bbf7d0"/><rect x="790" y="245" width="95" height="55" fill="#bfdbfe"/><rect x="885" y="245" width="95" height="55" fill="#f1f5f9"/><rect x="980" y="245" width="85" height="55" fill="#f1f5f9"/></g>
  <text x="30" y="345">不同颜色代表不同请求；逻辑上连续的 KV 不必占用物理连续显存。请求结束后，其块可迅速回收给新请求。</text><text x="30" y="380">Prefix Caching 还可让完全相同的前缀引用已有块，但需考虑缓存容量、命中率与哈希/管理开销。</text>
</svg>

### 7.2 安装与最小服务

生产环境建议使用官方兼容镜像并固定版本；模型仓库中的自定义代码相当于执行第三方代码，`--trust-remote-code` 只应对已审查来源启用。

```bash
pip install -U vllm

vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [{"role":"user","content":"解释 KV Cache"}],
    "temperature": 0.2,
    "max_tokens": 256
  }'
```

模型名称仅作命令示例，不表示该模型与任意 vLLM 版本必然兼容。部署前应查看模型支持列表、模型卡和许可证。

### 7.3 参数分组与含义

#### 模型与精度

| 参数 | 含义 | 调整原则 |
|---|---|---|
| `--model` | Hugging Face 名称或本地路径 | 锁定 revision，保证可复现 |
| `--tokenizer` | Tokenizer 来源 | 通常与模型一致，模板和特殊 Token 必须匹配 |
| `--dtype` | 模型计算/加载精度选择 | 支持 BF16 的硬件通常优先验证 BF16；以模型卡为准 |
| `--quantization` | 指定量化实现或读取量化配置 | 权重格式、硬件和内核必须兼容，并做精度回归 |
| `--load-format` | 权重加载格式 | 默认 `auto` 通常足够；特定分片格式按文档设置 |
| `--trust-remote-code` | 执行仓库自定义实现 | 安全敏感；不要为“能跑起来”无条件开启 |

#### 上下文与显存

| 参数 | 含义 | 调整原则 |
|---|---|---|
| `--max-model-len` | 单序列允许的最大上下文长度 | 按业务 P99 与硬上限设置；越大通常压缩并发容量 |
| `--gpu-memory-utilization` | 当前实例可用于执行器的显存比例目标 | 从保守值起步，给驱动、通信和其他进程留余量 |
| `--kv-cache-dtype` | KV Cache 数据类型 | 低精度可省显存，必须验证硬件支持与质量变化 |
| `--cpu-offload-gb` | 每 GPU 使用的 CPU 权重卸载容量 | 像“扩展容量”，但每次前向可能产生总线传输 |
| `--swap-space` | 每 GPU 对应 CPU 交换空间 | 与请求状态换出相关；不是无成本显存 |
| `--enable-prefix-caching` | 复用相同前缀的 KV Cache | 重复长系统提示或共享文档前缀时测试收益 |

显存近似由模型权重、KV Cache、激活/工作区、CUDA Graph、通信缓冲和运行时开销组成。不能用“参数量 × 位宽”作为完整显存答案。

#### 调度与批处理

| 参数 | 含义 | 典型权衡 |
|---|---|---|
| `--max-num-seqs` | 一个调度批次中可处理的最大序列数 | 提高并发机会，但增加状态和 KV 压力 |
| `--max-num-batched-tokens` | 一轮中调度的 Token 总预算 | 大值倾向吞吐，小值可能改善 Decode 交互性；需实测 |
| `--enable-chunked-prefill` | 长 Prefill 分块 | 减少长输入独占，但改变 TTFT/TPOT 权衡 |
| `--scheduling-policy` | 请求优先级/调度策略 | 可选项随版本变化，以 CLI 为准 |

#### 并行

| 参数/能力 | 含义 | 使用建议 |
|---|---|---|
| `--tensor-parallel-size` | 层内张量分片 GPU 数 | 单卡放不下或需多卡算单请求；优先同一高速互联域 |
| `--pipeline-parallel-size` | 连续层的流水线阶段数 | 跨设备放置深模型；关注阶段均衡 |
| `--data-parallel-size` | 模型副本/数据并行规模 | 模型可装入每个副本时提高总服务吞吐 |
| `--enable-expert-parallel` | 对 MoE 专家采用 EP | 仅适用于支持的 MoE 模型与并行组合 |
| `--decode-context-parallel-size` | Decode 上下文并行规模 | 属于版本敏感高级功能，严格核对约束 |
| `--distributed-executor-backend` | 多进程/集群执行后端 | 单机与多机按当前支持矩阵选择 |

### 7.4 vLLM 性能调优目标

性能调优不是追求单个最高数字，而是在给定硬件、模型和工作负载下，满足目标延迟后尽可能提高有效吞吐。常见目标包括：

- 降低 TTFT，改善请求排队和 Prefill 延迟。
- 降低 TPOT/ITL，提高持续生成速度与流式流畅度。
- 提高 Request Throughput 和 Token Throughput。
- 提高满足 TTFT、TPOT 等 SLO 的 Goodput。
- 在不发生显存不足的前提下提高 KV Cache 容量和最大并发。
- 减少 TP、PP、EP 等分布式推理的通信与等待开销。
- 降低单 Token GPU 时间、显存占用、功耗与推理成本。

这些目标往往相互制约。例如，增大批次通常有利于吞吐，却可能提高排队时间和 P99 TTFT；扩大最大上下文可以接受更长请求，却会挤压 KV Cache 并发容量。因此每轮实验必须先声明主指标和约束指标。

### 7.5 一套可解释的性能调优顺序

**第一步：定义 SLO 和流量。** 收集输入/输出 Token 的 P50/P95/P99、峰值请求率、公共前缀比例，并分别设定 TTFT、TPOT、失败率目标。没有目标就不存在“最优参数”。

**第二步：建立最小基线。** 除模型、精度、实际最大长度与必要并行外尽量使用默认值。预热后测并发 1、业务常态并发和压力并发。

**第三步：确定显存容量边界。** 测量模型权重、KV Cache 和运行时工作区的显存占用；根据业务上下文长度确定 `max-model-len`，再调节 `gpu-memory-utilization`、KV Cache dtype、量化方式及 TP/PP。CPU offload 是用主机内存和总线带宽换 GPU 容量，通常不应作为首选加速手段。

**第四步：调度旋钮单变量实验。** 对 `max-num-seqs`、`max-num-batched-tokens`、Chunked Prefill、Prefix Caching 分别做 A/B；记录 P50/P99 与 Goodput，而非只看聚合 tok/s。

**第五步：优化并行拓扑。** 单卡能装下时比较多 DP 副本与 TP；TP 组尽量留在 NVLink/NVSwitch 节点内；MoE 再评估 EP、专家负载均衡和 All-to-All 通信；跨节点部署重点观察网络带宽和通信等待。

**第六步：寻找性能拐点。** 逐级增加并发或请求率，绘制吞吐、Goodput、TTFT P99、TPOT P99 和显存曲线。最佳配置通常位于吞吐接近饱和、但尾延迟尚未陡增的位置，而不是系统完全过载的位置。

### 7.6 性能症状—瓶颈—调优方向

| 性能症状 | 可能瓶颈 | 调优方向 |
|---|---|---|
| KV Cache 容量不足 | 最大上下文过大、KV dtype 较高、权重占用过多 | 按业务长度降低 `max-model-len`；测试低精度 KV、权重量化或增加合理并行 |
| 高并发时显存成为上限 | 活跃序列和批量 Token 过多 | 调节 `max-num-seqs`、`max-num-batched-tokens` 和请求长度分布 |
| TTFT 高 | 排队、长 Prefill、批量预算分配、TP 通信 | 区分 queue/prefill；测试 Chunked Prefill、请求分池与批量 Token 预算 |
| TPOT/ITL 高 | Decode 显存带宽瓶颈、有效批量不足、集合通信慢 | 提高适度并发；比较量化内核；优化 DP/TP/PP/EP 拓扑 |
| 聚合吞吐不足 | 批量不足、调度预算过小、GPU 未饱和或通信占比高 | 增加序列/Token 批量；检查 GPU 时间线与通信；比较 DP 副本和模型并行 |
| 吞吐高但 Goodput 低 | 过度批处理导致 P99 超出 SLO | 缩小批量预算或最大并发，在 SLO 约束下寻找饱和点 |
| Prefix Cache 收益低 | 前缀不完全相同、前缀短、缓存命中率低 | 测量命中率和可复用 Token 数；移除前缀中的动态字段 |
| 多 GPU 扩展效率低 | PCIe/NVLink/NCCL/All-to-All 通信占比过高 | 将高频通信组放在高速互联域；减小并行规模或改用 DP/混合并行 |
| 长短请求相互干扰 | 长 Prefill 挤压 Decode 或短请求 | 测试 Chunked Prefill；按长度分池；为交互与离线流量设置不同配置 |

### 7.7 vLLM 压测示例

```bash
vllm bench serve \
  --backend vllm \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/completions \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset-name random \
  --num-prompts 1000 \
  --random-input-len 1024 \
  --random-output-len 256 \
  --max-concurrency 32 \
  --save-result
```

随机数据适合控制长度，真实数据适合还原模板、EOS、前缀和长度相关性。可靠报告应同时包含两类测试。

### 本章来源

1. vLLM, [官方文档](https://docs.vllm.ai/).
2. vLLM, [Engine Arguments](https://docs.vllm.ai/en/latest/configuration/engine_args/).
3. vLLM, [Parallelism and Scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/).
4. vLLM, [Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/).
5. Kwon et al., [PagedAttention/vLLM 论文](https://arxiv.org/abs/2309.06180).

---

## 8. 生产部署、可观测性与综合实践

### 8.1 从“能调用”到“能运营”

模型服务不是一个裸露的 GPU 端口。生产系统还需要鉴权、配额、限流、排队、超时、取消、负载均衡、灰度、观测、数据治理和降级。长请求若没有准入控制，可能占满 KV Cache；客户端断开但服务端不取消生成，会继续浪费计算。

<svg class="chapter-figure" viewBox="0 0 1120 440" role="img" aria-label="生产级 LLM 服务架构">
  <defs><marker id="arrow8" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#334155"/></marker></defs>
  <g font-size="15"><rect x="25" y="65" width="130" height="70" rx="12" fill="#e0f2fe" stroke="#0284c7"/><text x="90" y="105" text-anchor="middle" font-weight="700">客户端 / Agent</text><rect x="205" y="45" width="180" height="110" rx="12" fill="#ede9fe" stroke="#7c3aed"/><text x="295" y="80" text-anchor="middle" font-weight="700">API Gateway</text><text x="295" y="106" text-anchor="middle">鉴权 / 配额 / 限流</text><text x="295" y="130" text-anchor="middle">脱敏 / 审计</text><rect x="440" y="45" width="185" height="110" rx="12" fill="#fef3c7" stroke="#d97706"/><text x="532" y="80" text-anchor="middle" font-weight="700">Router / Queue</text><text x="532" y="106" text-anchor="middle">准入 / 优先级</text><text x="532" y="130" text-anchor="middle">负载均衡 / 取消</text><rect x="680" y="25" width="185" height="70" rx="12" fill="#dcfce7" stroke="#16a34a"/><text x="772" y="58" text-anchor="middle" font-weight="700">vLLM 副本 A</text><text x="772" y="80" text-anchor="middle">GPU Pool 1</text><rect x="680" y="115" width="185" height="70" rx="12" fill="#dcfce7" stroke="#16a34a"/><text x="772" y="148" text-anchor="middle" font-weight="700">vLLM 副本 B</text><text x="772" y="170" text-anchor="middle">GPU Pool 2</text><rect x="920" y="65" width="170" height="70" rx="12" fill="#fee2e2" stroke="#dc2626"/><text x="1005" y="95" text-anchor="middle" font-weight="700">模型/适配器仓库</text><text x="1005" y="118" text-anchor="middle">版本与许可证</text></g>
  <g stroke="#334155" stroke-width="2" marker-end="url(#arrow8)"><line x1="155" y1="100" x2="200" y2="100"/><line x1="385" y1="100" x2="435" y2="100"/><line x1="625" y1="90" x2="675" y2="60"/><line x1="625" y1="110" x2="675" y2="150"/><line x1="920" y1="100" x2="870" y2="80"/></g>
  <rect x="120" y="250" width="880" height="125" rx="16" fill="#f8fafc" stroke="#475569"/><text x="560" y="280" text-anchor="middle" font-weight="700">可观测性平面</text><text x="560" y="310" text-anchor="middle">请求率 · 错误率 · 队列时间 · TTFT/TPOT P99 · Goodput · KV Cache · GPU 显存/利用率/功耗</text><text x="560" y="340" text-anchor="middle">Metrics（Prometheus） · Logs（脱敏） · Traces（OpenTelemetry） · Alerts · 版本/配置关联</text>
  <g stroke="#64748b" stroke-dasharray="5 5"><line x1="295" y1="155" x2="360" y2="250"/><line x1="532" y1="155" x2="520" y2="250"/><line x1="772" y1="185" x2="700" y2="250"/></g>
</svg>

### 8.2 最小生产控制面

- **入口**：TLS、API Key/OAuth、租户配额、内容长度限制、速率限制。
- **调度**：按模型、延迟等级和长短请求分池；支持超时、取消、背压和队列上限。
- **版本**：模型权重、Tokenizer、Chat Template、推理镜像和参数作为一个不可分割的发布单元。
- **灰度**：小流量比较质量、性能、错误率和成本；能够快速回滚。
- **安全**：提示与输出日志脱敏；审查远程代码；最小权限访问模型与数据；遵守模型许可证。
- **容灾**：健康检查、故障摘除、跨副本重试策略；流式响应开始后重试需要谨慎，避免重复内容。

### 8.3 监控看板

至少包括四层：

1. **业务层**：请求量、成功率、租户、模型版本、成本。
2. **体验层**：队列时间、TTFT、TPOT、E2E 的 P50/P95/P99、超时与取消。
3. **引擎层**：运行/等待请求、输入输出 Token、KV Cache 使用与命中、抢占或调度状态。
4. **资源层**：GPU 利用率、显存、功耗、温度、时钟、PCIe/NVLink/NCCL、CPU、内存和网络。

告警需要与 SLO 和持续窗口结合。一次瞬时 GPU 100% 不等于故障；持续 Goodput 下降、P99 超标并伴随队列增长才更接近用户可感知问题。

### 8.4 综合实验路线

#### 实验一：并行策略

在相同总 GPU 数下比较：多 DP 副本、TP、TP+DP；若为 MoE，再比较 EP。记录显存、TTFT/TPOT、聚合吞吐、通信带宽和故障影响范围。

#### 实验二：调度与缓存

使用“重复长前缀”和“完全随机前缀”两组负载测试 Prefix Caching；使用长短 Prompt 混合流量测试 Chunked Prefill，解释平均值与 P99 的变化。

#### 实验三：量化

比较 BF16/FP16 与受支持的 FP8/INT8/INT4 权重，同时测显存、吞吐、TTFT/TPOT和业务质量集。不能只用几条肉眼对话判断精度。

#### 实验四：容量规划

从目标 QPS、长度分布和 SLO 出发找单副本 Goodput，再加入峰值系数、故障冗余和发布余量，计算副本数与 GPU 数。容量规划结果必须注明模型、版本、硬件和流量假设。

### 8.5 最终验收清单

- 能解释 Attention、Prefill、Decode、KV Cache、PagedAttention 和 Continuous Batching。
- 能准确区分 DP、TP、PP、EP、SP、CP、DCP 切分的对象和通信代价。
- 能在固定条件下比较 vLLM、SGLang、TensorRT-LLM、TGI 与 llama.cpp 等候选。
- 能定义 TTFT、TPOT、ITL、E2E、吞吐、Goodput 和分位数。
- 能把模型质量评测与系统性能评测分开，并做量化回归。
- 能依据业务长度分布和 SLO 调整 vLLM，而不是复制网上参数。
- 能部署具备鉴权、限流、取消、监控、灰度和回滚能力的服务。
- 能提交包含原始配置、数据、结果、局限和来源的可复现报告。

### 本章来源

1. vLLM, [Production Metrics](https://docs.vllm.ai/en/latest/design/metrics/).
2. Prometheus, [官方文档](https://prometheus.io/docs/).
3. OpenTelemetry, [官方文档](https://opentelemetry.io/docs/).
4. NVIDIA, [DCGM Exporter](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html).

---

## 附录 A：缩写速查

| 缩写 | 全称 | 一句话解释 |
|---|---|---|
| DP | Data Parallelism | 复制模型，切分请求/数据 |
| TP | Tensor Parallelism | 切分单层内部张量 |
| PP | Pipeline Parallelism | 切分连续模型层 |
| EP | Expert Parallelism | 切分 MoE 专家 |
| SP | Sequence Parallelism | 沿序列维度分片部分激活/计算 |
| CP | Context Parallelism | 切分单条长上下文的序列维度 |
| DCP | Decode Context Parallelism | 面向 Decode 的上下文并行实现维度 |
| SFT | Supervised Fine-Tuning | 用指令与理想回答做监督微调 |
| RLHF | Reinforcement Learning from Human Feedback | 用人类偏好信号优化行为 |
| DPO | Direct Preference Optimization | 从成对偏好直接优化策略 |
| KV Cache | Key-Value Cache | 缓存历史注意力 K/V |
| TTFT | Time to First Token | 首 Token 延迟 |
| TPOT | Time per Output Token | 首 Token 后平均每输出 Token 时间 |
| ITL | Inter-Token Latency | 相邻流式输出间隔 |
| SLO | Service Level Objective | 服务质量目标 |

## 附录 B：引用与版本原则

- 原理性结论优先引用原始论文；参数和功能优先引用相应版本的官方文档。
- 本文外部链接检索日期为 2026-08-26。框架默认值和兼容矩阵可能变化，应保存部署时的文档版本或 Git commit。
- 文中命令用于展示方法，不构成对特定模型、驱动、GPU 或框架版本兼容性的保证。
