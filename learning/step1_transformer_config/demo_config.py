"""
Step 1 Demo: 探索 TransformerConfig 和 ModelParallelConfig
运行方式：
    docker exec megatron python3 /data/lrz/Megatron-LM/learning/step1_transformer_config/demo_config.py
"""

import torch
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.model_parallel_config import ModelParallelConfig


def print_config(name, cfg):
    """打印配置的关键参数"""
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    # ModelParallelConfig 的参数
    print(f"\n--- 并行配置 (ModelParallelConfig) ---")
    print(f"  tensor_model_parallel_size:  {cfg.tensor_model_parallel_size}")
    print(f"  pipeline_model_parallel_size:{cfg.pipeline_model_parallel_size}")
    print(f"  sequence_parallel:           {cfg.sequence_parallel}")
    print(f"  context_parallel_size:       {cfg.context_parallel_size}")
    print(f"  bf16:                        {cfg.bf16}")
    print(f"  params_dtype:                {cfg.params_dtype}")

    # TransformerConfig 的参数
    print(f"\n--- 模型结构 (TransformerConfig) ---")
    print(f"  num_layers:                  {cfg.num_layers}")
    print(f"  hidden_size:                 {cfg.hidden_size}")
    print(f"  num_attention_heads:         {cfg.num_attention_heads}")
    print(f"  kv_channels:                 {cfg.kv_channels}")
    print(f"  ffn_hidden_size:             {cfg.ffn_hidden_size}")
    print(f"  normalization:               {cfg.normalization}")
    print(f"  gated_linear_unit:           {cfg.gated_linear_unit}")
    print(f"  activation_func:             {cfg.activation_func}")
    print(f"  apply_residual_connection_post_layernorm: {cfg.apply_residual_connection_post_layernorm}")


# ===== Demo 1：观察继承关系 =====
print("=" * 60)
print("  Demo 1: TransformerConfig 继承自 ModelParallelConfig")
print("=" * 60)
print(f"\n  isinstance(TransformerConfig(...), ModelParallelConfig) = ", end="")
cfg = TransformerConfig(num_layers=2, hidden_size=64, num_attention_heads=4, use_cpu_initialization=True)
print(isinstance(cfg, ModelParallelConfig))
print(f"\n  即使没有显式设置并行参数，TransformerConfig 依然拥有它们：")
print(f"    tensor_model_parallel_size  = {cfg.tensor_model_parallel_size}  (默认值)")
print(f"    pipeline_model_parallel_size = {cfg.pipeline_model_parallel_size}  (默认值)")


# ===== Demo 2：小模型配置（类似学习测试用） =====
print_config("Demo 2: 小模型 (类似 GPT-2 Small)", cfg)


# ===== Demo 3：中等模型配置（类似 LLaMA-7B） =====
cfg_llama7b = TransformerConfig(
    # 模型结构
    num_layers=32,
    hidden_size=4096,
    num_attention_heads=32,
    ffn_hidden_size=11008,  # LLaMA 不用 4x，而是约 2.7x
    normalization="RMSNorm",
    gated_linear_unit=True,  # SwiGLU
    # 并行
    tensor_model_parallel_size=1,
    pipeline_model_parallel_size=1,
    # 精度
    bf16=True,
    params_dtype=torch.bfloat16,
    # 初始化
    use_cpu_initialization=True,
)
print_config("Demo 3: LLaMA-7B 风格配置", cfg_llama7b)


# ===== Demo 4：大模型 + 张量并行 =====
cfg_large_tp = TransformerConfig(
    num_layers=96,
    hidden_size=12288,
    num_attention_heads=96,
    # 并行配置
    tensor_model_parallel_size=4,   # 每层切到 4 张 GPU
    pipeline_model_parallel_size=2,  # 96 层分到 2 个 stage，每 stage 48 层
    sequence_parallel=True,          # 序列并行（配合 TP 使用）
    # 精度
    bf16=True,
    params_dtype=torch.bfloat16,
    pipeline_dtype=torch.bfloat16,   # PP 通信时使用的精度（PP>1 时必填）
    use_cpu_initialization=True,
)
print_config("Demo 4: 大模型 + TP=4, PP=2", cfg_large_tp)


# ===== Demo 5：自动计算的参数 =====
print(f"\n{'='*60}")
print(f"  Demo 5: 自动计算的字段")
print(f"{'='*60}")

cfg_test = TransformerConfig(
    num_layers=12,
    hidden_size=768,
    num_attention_heads=12,
    use_cpu_initialization=True,
)
print(f"\n  hidden_size={cfg_test.hidden_size}, num_attention_heads={cfg_test.num_attention_heads}")
print(f"  → kv_channels 自动计算为: {cfg_test.kv_channels}  (= {cfg_test.hidden_size} / {cfg_test.num_attention_heads})")

cfg_test2 = TransformerConfig(
    num_layers=12,
    hidden_size=768,
    num_attention_heads=12,
    ffn_hidden_size=None,  # 不设置
    use_cpu_initialization=True,
)
print(f"\n  ffn_hidden_size=None 时自动计算为: {cfg_test2.ffn_hidden_size}  (= 4 * {cfg_test2.hidden_size})")

# GQA 示例
cfg_gqa = TransformerConfig(
    num_layers=32,
    hidden_size=4096,
    num_attention_heads=32,
    num_query_groups=8,  # 32 个 query head，但只有 8 组 KV
    use_cpu_initialization=True,
)
print(f"\n  Grouped Query Attention (GQA):")
print(f"    num_attention_heads={cfg_gqa.num_attention_heads} (Q heads)")
print(f"    num_query_groups={cfg_gqa.num_query_groups} (KV groups)")
print(f"    → 每 {cfg_gqa.num_attention_heads // cfg_gqa.num_query_groups} 个 Q head 共享一组 KV")


# ===== Demo 6：Pre-Norm vs Post-Norm =====
print(f"\n{'='*60}")
print(f"  Demo 6: Pre-Norm vs Post-Norm")
print(f"{'='*60}")

cfg_pre = TransformerConfig(
    num_layers=2, hidden_size=64, num_attention_heads=4,
    apply_residual_connection_post_layernorm=False,  # Pre-Norm（默认）
    use_cpu_initialization=True,
)
cfg_post = TransformerConfig(
    num_layers=2, hidden_size=64, num_attention_heads=4,
    apply_residual_connection_post_layernorm=True,   # Post-Norm
    use_cpu_initialization=True,
)

print(f"\n  Pre-Norm (默认，现代模型):")
print(f"    x = x + Attention(LayerNorm(x))")
print(f"    apply_residual_connection_post_layernorm = {cfg_pre.apply_residual_connection_post_layernorm}")
print(f"\n  Post-Norm (原始 Transformer):")
print(f"    x = LayerNorm(x + Attention(x))")
print(f"    apply_residual_connection_post_layernorm = {cfg_post.apply_residual_connection_post_layernorm}")


print(f"\n{'='*60}")
print(f"  Step 1 Demo 完成！")
print(f"{'='*60}")
