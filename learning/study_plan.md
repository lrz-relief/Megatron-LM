# Megatron-LM 学习规划

## 学习目标
1. 理解 Transformer 架构的核心组件及其在 Megatron 中的实现
2. 掌握 Megatron 的并行训练模式（TP / PP / DP / EP / CP）
3. 能够阅读和修改 Megatron 源码，为实际训练任务做准备

---

## 第一阶段：Transformer 核心结构

> 目标：理解单个 Transformer Layer 的完整组成，从底层组件到上层组装

### Step 1：配置系统 — 理解 Transformer 的"参数表"
- 文件：`megatron/core/transformer/transformer_config.py`
- 要点：
  - `TransformerConfig` 类定义了 Transformer 所有的超参数
  - 包括 hidden_size、num_layers、num_attention_heads、ffn_hidden_size 等
  - 理解哪些参数影响显存，哪些影响通信量
  - 同时参考 `megatron/core/model_parallel_config.py`（并行相关配置的基类）

### Step 2：LayerNorm — 最简单的组件热身
- 文件：`megatron/core/transformer/torch_layer_norm.py`
- 要点：
  - 对比 PyTorch 原生 `nn.LayerNorm` 和 Megatron 的实现
  - 理解为何需要自定义实现（融合 kernel、FP8 支持等）

### Step 3：Attention — Transformer 的核心
- 文件：`megatron/core/transformer/attention.py`
- 文件：`megatron/core/transformer/dot_product_attention.py`
- 要点：
  - `ParallelAttention` 类的完整流程
  - Q/K/V 线性投影、注意力计算、输出投影
  - Flash Attention / Multi-Head Attention / Grouped Query Attention 的区别
  - 理解 `attention_mask` 和 `rotary_pos_emb`（RoPE）的处理

### Step 4：MLP — 前馈网络
- 文件：`megatron/core/transformer/mlp.py`
- 要点：
  - 标准的 two-layer MLP（Linear -> Activation -> Linear）
  - SwiGLU / GELU 等激活函数的选择
  - MoE（Mixture of Experts）变体在 `megatron/core/transformer/moe/` 目录下

### Step 5：Transformer Layer — 组装单层
- 文件：`megatron/core/transformer/transformer_layer.py`
- 要点：
  - 如何将 LayerNorm + Attention + LayerNorm + MLP 组装成一层的
  - Pre-Norm vs Post-Norm 的区别
  - 残差连接（residual connection）的实现方式
  - 理解 `TransformerLayer.submodules` 的设计

### Step 6：Transformer Block — 堆叠多层
- 文件：`megatron/core/transformer/transformer_block.py`
- 要点：
  - 如何将多个 Transformer Layer 堆叠成完整的网络
  - 最终的 hidden_states 输出和 layernorm 处理

---

## 第二阶段：Megatron 并行模式

> 目标：理解 Megatron 如何将一个模型分布到多张/多台 GPU 上训练

### Step 7：并行状态管理 — 理解"谁在哪"
- 文件：`megatron/core/parallel_state.py`
- 要点（核心中的核心）：
  - 各类 Process Group 的初始化和管理
  - TP（Tensor Parallel）、PP（Pipeline Parallel）、DP（Data Parallel）、EP（Expert Parallel）的 group 是如何划分的
  - `get_tensor_model_parallel_group()`、`get_pipeline_model_parallel_group()` 等函数的含义
  - 理解一张 GPU 同时属于多个通信组的概念（虚拟并行度）

### Step 8：Tensor Parallelism（TP）— 切分张量
- 文件：`megatron/core/tensor_parallel/layers.py`（ColumnParallelLinear / RowParallelLinear）
- 文件：`megatron/core/tensor_parallel/mappings.py`（`copy_to_tensor_model_parallel_region` 等操作）
- 要点：
  - **Column Parallel**：权重按列切分，每个 GPU 持有权重的一部分，输出需要 all-reduce
  - **Row Parallel**：权重按行切分，输入需要先 scatter，每个 GPU 计算部分结果后 all-reduce
  - Attention 中 Q/K/V 的并行方式
  - 以一个 GPT Layer 为例，画出 TP=2 时 attention 和 MLP 的切分方式
  - 理解通信原语：`all-reduce`、`all-gather`、`reduce-scatter`

### Step 9：Pipeline Parallelism（PP）— 切分层
- 文件：`megatron/core/pipeline_parallel/schedules.py`
- 文件：`megatron/core/pipeline_parallel/p2p_communication.py`
- 要点：
  - 将模型的不同层放到不同 GPU 上（GPU0: layer0-7, GPU1: layer8-15, ...）
  - **1F1B Schedule**：forward 和 backward 交替进行，减少 bubble（空闲等待时间）
  - 点对点通信（send/recv）：层与层之间如何传递激活值
  - 理解 micro-batch 的概念：一个大 batch 拆成多个 micro-batch 填充 pipeline
  - 画出一个 PP=4, 4个 micro-batch 的 1F1B 时序图

### Step 10：Data Parallelism（DP）— 切分数据
- 文件：`megatron/core/distributed/distributed_data_parallel.py`
- 要点：
  - 每个 (TP, PP) 组维护一份完整的模型副本
  - 梯度的 all-reduce 同步
  - 与标准 PyTorch DDP 的区别
  - ZeRO 优化的思路（梯度分片、参数分片）在 `megatron/core/distributed/param_and_grad_buffer.py` 中

### Step 11：Expert Parallelism（EP）— MoE 专属
- 文件：`megatron/core/resharding/`
- 要点（进阶，了解即可）：
  - MoE 模型中不同 Expert 分布在不同 GPU 上
  - Token routing 和 all-to-all 通信
  - EP 与 TP 可以同时使用（EP+TP）

### Step 12：Context Parallelism（CP）— 长序列扩展
- 文件：`megatron/core/pipeline_parallel/hybrid_cp_schedule.py`
- 要点（进阶，了解即可）：
  - 将超长序列切分到多个 GPU 上计算 attention
  - 解决超长序列单 GPU 显存不够的问题

---

## 第三阶段：端到端串联

### Step 13：从 GPT 模型看完整组装
- 文件：`megatron/core/models/gpt/gpt_model.py`
- 文件：`megatron/core/models/gpt/gpt_layer_spec.py`
- 要点：
  - `GPTModel` 如何用 TransformerBlock + embedding + output layer 组装成完整模型
  - `GPTLayerSpec` 如何描述每一层的结构（哪些用 TP，哪些不需要）

### Step 14：从训练脚本看启动流程
- 文件：`examples/gpt3/pretrain_gpt.py`（或 `examples/llama/` 下的最新示例）
- 文件：`megatron/training/training.py`
- 要点：
  - 模型初始化流程
  - 数据加载和 tokenization
  - 训练循环：forward -> backward -> grad sync -> optimizer step
  - 检查点保存和加载
  - 学习率调度

### Step 15：动手实践
- 使用 `examples/gpt3/` 或 `examples/llama/` 中的配置，在 1-2 张 GPU 上跑一个小的 GPT 训练
- 尝试修改模型配置（层数、隐藏维度等），观察变化
- 尝试修改 TP/PP 配置，对比单卡和多卡的训练结果是否一致

---

## 学习建议

1. **由浅入深**：先读 Transformer 结构（第一阶段），再学并行（第二阶段）
2. **画图辅助**：每个并行模式都建议画一张数据流图，标注通信发生在哪里
3. **善用调试**：可以在代码中加 `print` 或用 `pdb` 跟踪 tensor 的 shape 变化
4. **参考官方文档**：https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html
5. **向我提问**：遇到任何不理解的地方，我可以结合具体代码行号为你解释

## 关键代码文件索引

| 模块 | 文件路径 |
|------|---------|
| Transformer 配置 | `megatron/core/transformer/transformer_config.py` |
| 并行配置 | `megatron/core/model_parallel_config.py` |
| Attention | `megatron/core/transformer/attention.py` |
| MLP | `megatron/core/transformer/mlp.py` |
| Transformer Layer | `megatron/core/transformer/transformer_layer.py` |
| Transformer Block | `megatron/core/transformer/transformer_block.py` |
| LayerNorm | `megatron/core/transformer/torch_layer_norm.py` |
| 并行状态 | `megatron/core/parallel_state.py` |
| Tensor Parallel | `megatron/core/tensor_parallel/layers.py` |
| Pipeline Schedule | `megatron/core/pipeline_parallel/schedules.py` |
| Data Parallel | `megatron/core/distributed/distributed_data_parallel.py` |
| GPT 模型 | `megatron/core/models/gpt/gpt_model.py` |
| GPT 训练示例 | `examples/gpt3/pretrain_gpt.py` |
| LLaMA 训练示例 | `examples/llama/` |
