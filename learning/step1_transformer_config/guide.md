# Step 1：配置系统 — 理解 Transformer 的"参数表"

## 为什么要学这一步？

1. **Config 是贯穿 Megatron 全局的入口**：后续你会阅读 Attention、MLP、TransformerLayer、GPTModel 等所有组件的源码，它们无一例外都接收一个 `TransformerConfig` 参数。不理解 Config，就无法理解任何一个组件如何工作。

2. **训练一个模型，本质就是填一张配置表**：实际使用 Megatron 时，你80%的工作是在调整配置参数——改模型大小、切换并行策略、调整精度。Config 里的每个字段都直接对应你训练脚本里的一个命令行参数。现在搞清楚它们，后面实际训练时才不会盲目调参。

3. **为阅读后续源码建立词汇表**：Config 里定义的字段名（如 `hidden_size`、`kv_channels`、`num_query_groups`、`gated_linear_unit`）就是后续源码中的核心变量。先在这里认识它们，后面读代码时就不会被一堆陌生参数名卡住。

4. **理解不同模型架构的差异本质**：GPT-2 用 LayerNorm + GELU，LLaMA 用 RMSNorm + SwiGLU，DeepSeek 用 GQA + MoE——这些差异在源码层面就是一个个配置字段的不同取值。学完这一步，你就能从 Config 一眼看出一个模型的大致架构。

---

## 学习目标

通过阅读 `TransformerConfig` 和 `ModelParallelConfig` 的源码，理解 Megatron 如何用一个配置对象控制 Transformer 的所有行为：模型结构、并行策略、精度、优化开关等。

---

## 1.1 两个配置类的继承关系

Megatron 的配置分为两层：

```
ModelParallelConfig          ← 基类：并行策略、训练精度、优化开关
    └── TransformerConfig   ← 子类：模型结构（层数、维度、注意力等）
```

- **`ModelParallelConfig`**（文件：`megatron/core/model_parallel_config.py`）：不管你训练什么模型，只要用 Megatron 的并行能力，就需要这个基类。
- **`TransformerConfig`**（文件：`megatron/core/transformer/transformer_config.py`）：继承自 `ModelParallelConfig`，专门定义 Transformer 模型的结构参数。

**动手**：打开这两个文件，先用眼睛扫一遍所有字段名和注释，不需要理解每个细节，建立整体印象即可。

---

## 1.2 ModelParallelConfig — 并行相关参数（基类）

这个文件定义了 6 类参数，请按顺序阅读：

### (1) 模型并行（Model Parallelism）

| 字段 | 默认值 | 含义 |
|------|--------|------|
| `tensor_model_parallel_size` | 1 | 张量并行度：一张 Transformer Layer 内部切分到几张 GPU |
| `pipeline_model_parallel_size` | 1 | 流水线并行度：不同层分配到不同 GPU |
| `sequence_parallel` | False | 序列并行：沿序列维度并行化，节省显存 |
| `context_parallel_size` | 1 | 上下文并行：处理超长序列 |
| `expert_model_parallel_size` | 1 | 专家并行度（MoE 专用） |

**关键理解**：
- `tensor_model_parallel_size=2` 意味着每个 Transformer Layer 的权重被切分到 2 张 GPU 上
- `pipeline_model_parallel_size=4` 意味着 24 层的模型，每 6 层放一张 GPU（24/4=6）
- 这些参数的乘积不能超过总 GPU 数

**源码位置**：`model_parallel_config.py:20-78`

### (2) 训练精度（Precision）

| 字段 | 默认值 | 含义 |
|------|--------|------|
| `fp16` | False | 使用 FP16 混合精度 |
| `bf16` | False | 使用 BF16 混合精度（推荐，L40 支持） |
| `params_dtype` | float32 | 权重初始化的数据类型 |

**源码位置**：`model_parallel_config.py:101-108`

### (3) 优化开关（Optimizations）

这里有大量 `tp_comm_overlap` 开头的参数，它们控制通信与计算的重叠，是提升训练效率的关键。

**现在跳过**：这些细节等到第二阶段学并行时再回头看。

**源码位置**：`model_parallel_config.py:163-283`

### (4) 流水线并行（Pipeline Parallel）

控制 PP 通信的细节（点对点通信、overlap 等）。

**现在跳过**：等学到 PP 时再回来。

**源码位置**：`model_parallel_config.py:288-366`

### (5) CPU Offloading

将激活值或权重卸载到 CPU，用时间换显存。

**源码位置**：`model_parallel_config.py:369-396`

---

## 1.3 TransformerConfig — 模型结构参数（子类）

这是你重点要掌握的部分。按功能分 6 组阅读：

### (1) 基本架构参数

请打开 `transformer_config.py:51-150`，阅读以下字段：

```python
num_layers: int = 0           # Transformer 总层数，比如 GPT-3 是 96 层
hidden_size: int = 0          # 隐藏维度，比如 4096、12288
num_attention_heads: int = 0  # 注意力头数，比如 32、96
ffn_hidden_size: int = None   # FFN 中间层维度，默认 4 * hidden_size
kv_channels: int = None       # 每个注意力头的维度，默认 hidden_size / num_attention_heads
num_query_groups: int = None  # GQA 分组数，None 表示标准 MHA
```

**动手思考**：
- 如果 `hidden_size=4096, num_attention_heads=32`，那么每个头的维度（`kv_channels`）是多少？
  - 答案：4096 / 32 = 128
- 如果 `ffn_hidden_size=None`，FFN 中间层有多大？
  - 答案：4 * 4096 = 16384

### (2) 归一化与残差

打开 `transformer_config.py:152-174`：

```python
normalization: str = "LayerNorm"    # 归一化类型：LayerNorm 或 RMSNorm
layernorm_epsilon: float = 1e-5     # 防止除零的小常数
fp32_residual_connection: bool      # 残差连接是否用 FP32（数值稳定性）
apply_residual_connection_post_layernorm: bool  # Pre-Norm vs Post-Norm
```

**关键理解**：
- **Pre-Norm**（默认，`apply_residual_connection_post_layernorm=False`）：先做 LayerNorm 再做 Attention/MLP
  - 公式：`x = x + Attention(LayerNorm(x))`
  - 现代模型（LLaMA、GPT-3）都用 Pre-Norm，训练更稳定
- **Post-Norm**：先做 Attention/MLP 再做 LayerNorm
  - 公式：`x = LayerNorm(x + Attention(x))`
  - 原始 Transformer 论文用的方式

### (3) MLP 相关

打开 `transformer_config.py:185-201`：

```python
gated_linear_unit: bool = False     # 是否使用 GLU（如 SwiGLU）
activation_func: Callable = F.gelu   # 激活函数
```

**关键理解**：
- 标准 MLP：两层 Linear + GELU
- GLU 变体（如 LLaMA 用的 SwiGLU）：第一层输出被切两半，一半走激活函数，另一半做 gate 相乘
  - `gated_linear_unit=True` 时启用

### (4) 注意力相关

打开 `transformer_config.py:119-137, 207-213, 408-414`：

```python
attention_backend: AttnBackend       # 注意力计算后端
attention_dropout: float = 0.1       # 注意力 dropout
apply_query_key_layer_scaling: bool  # QK 缩放，FP16 训练时提高数值稳定性
attention_softmax_in_fp32: bool      # softmax 是否用 FP32 计算
window_size: Optional[Tuple[int,int]]  # 滑动窗口注意力（如 Mistral）
```

### (5) 初始化方法

打开 `transformer_config.py:315-350`：

```python
init_method: Callable = None        # 权重初始化函数
init_method_std: float = 0.02       # 初始化标准差
output_layer_init_method: Callable  # 输出层初始化（更小的标准差）
```

**关键理解**：
- 输出层使用更小的初始化标准差（除以 `sqrt(2 * num_layers)`），防止初始时残差累积导致梯度爆炸

### (6) MoE 相关

打开 `transformer_config.py:203-205`：

```python
num_moe_experts: Optional[int] = None  # MoE 专家数量，None 表示不用 MoE
```

---

## 1.4 练习：创建你自己的 TransformerConfig

运行下面的 Demo，在容器内执行：

```bash
docker exec megatron python3 /data/lrz/Megatron-LM/learning/step1_transformer_config/demo_config.py
```

这个 Demo 会：
1. 创建不同规模的 TransformerConfig（小 / 中 / 大）
2. 打印每个配置的关键参数
3. 展示配置的继承关系

请先阅读 Demo 代码，理解每一行在做什么，然后再运行。

---

## 1.5 自检清单

学完这一步后，你应该能回答：

- [ ] `TransformerConfig` 继承自哪个类？
- [ ] 一个 7B 参数的模型（32 层，hidden_size=4096，32 头），`kv_channels` 是多少？
- [ ] Pre-Norm 和 Post-Norm 的区别是什么？
- [ ] `ffn_hidden_size` 不设置时会自动变成多少？
- [ ] `tensor_model_parallel_size=2` 和 `pipeline_model_parallel_size=2` 分别是什么意思？
- [ ] 为什么 `output_layer_init_method` 要用更小的标准差？

有任何问题，随时问我。
