# coding=utf-8
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" PyTorch LLaMA model."""
import math
from typing import List, Optional, Tuple, Union

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, SequenceClassifierOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import add_start_docstrings, add_start_docstrings_to_model_forward, logging, replace_return_docstrings
from transformers.models.llama.configuration_llama import LlamaConfig

from mem_eff_pt.eff_pretraining.rope_utils import build_llama_inv_freq







logger = logging.get_logger(__name__)

_CONFIG_FOR_DOC = "LlamaConfig"


# Copied from transformers.models.bart.modeling_bart._make_causal_mask
def _make_causal_mask(
    input_ids_shape: torch.Size, dtype: torch.dtype, device: torch.device, past_key_values_length: int = 0
):
    """
    Make causal mask used for bi-directional self-attention.
    """
    bsz, tgt_len = input_ids_shape
    mask = torch.full((tgt_len, tgt_len), torch.tensor(torch.finfo(dtype).min, device=device), device=device)
    mask_cond = torch.arange(mask.size(-1), device=device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
    mask = mask.to(dtype)

    if past_key_values_length > 0:
        mask = torch.cat([torch.zeros(tgt_len, past_key_values_length, dtype=dtype, device=device), mask], dim=-1)
    return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)


# Copied from transformers.models.bart.modeling_bart._expand_mask
def _expand_mask(mask: torch.Tensor, dtype: torch.dtype, tgt_len: Optional[int] = None):
    """
    Expands attention_mask from `[bsz, seq_len]` to `[bsz, 1, tgt_seq_len, src_seq_len]`.
    """
    bsz, src_len = mask.size()
    tgt_len = tgt_len if tgt_len is not None else src_len

    expanded_mask = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)

    inverted_mask = 1.0 - expanded_mask

    return inverted_mask.masked_fill(inverted_mask.to(torch.bool), torch.finfo(dtype).min)


class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)

        # convert into half-precision if necessary
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            hidden_states = hidden_states.to(self.weight.dtype)

        return self.weight * hidden_states


class LlamaRotaryEmbedding(torch.nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()
        inv_freq = build_llama_inv_freq(dim, base, device=device)
        self.register_buffer("inv_freq", inv_freq)

        # Build here to make `torch.jit.trace` work.
        self.max_seq_len_cached = max_position_embeddings
        t = torch.arange(self.max_seq_len_cached, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, x, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]
        # This `if` block is unlikely to be run after we build sin/cos in `__init__`. Keep the logic here just in case.
        if seq_len > self.max_seq_len_cached:
            self.max_seq_len_cached = seq_len
            t = torch.arange(self.max_seq_len_cached, device=x.device, dtype=self.inv_freq.dtype)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            # Different from paper, but it uses a different permutation in order to obtain the same calculation
            emb = torch.cat((freqs, freqs), dim=-1).to(x.device)
            self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
            self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)
        return (
            self.cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
        )


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    # The first two dimensions of cos and sin are always 1, so we can `squeeze` them.
    cos = cos.squeeze(1).squeeze(0)  # [seq_len, dim]
    sin = sin.squeeze(1).squeeze(0)  # [seq_len, dim]
    cos = cos[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    sin = sin[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def _init_rope_score_metric_buffers(module: nn.Module, head_dim: int) -> None:
    num_pairs = head_dim // 2
    module.register_buffer("rope_score_S_q", torch.zeros(num_pairs, dtype=torch.float32), persistent=False)
    module.register_buffer("rope_score_S_k", torch.zeros(num_pairs, dtype=torch.float32), persistent=False)
    module.register_buffer("rope_score_num_updates", torch.zeros((), dtype=torch.long), persistent=False)
    module.rope_score_metric_enabled = False
    module.rope_score_metric_num_pairs = 512
    module.rope_score_metric_beta = 0.99
    module.rope_score_metric_forward_id = None
    module.rope_score_metric_last_forward_id = None


def _sample_causal_token_pairs(seq_len: int, num_pairs: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    m_idx = torch.randint(0, seq_len, (num_pairs,), device=device)
    n_idx = torch.floor(torch.rand(num_pairs, device=device) * (m_idx + 1).float()).long()
    return m_idx, n_idx


@torch.no_grad()
def _maybe_update_rope_score_metric(
    module,
    query_states_pre_rope: torch.Tensor,
    key_states_pre_rope: torch.Tensor,
    inv_freq: torch.Tensor,
    position_ids: Optional[torch.LongTensor],
) -> None:
    if not getattr(module, "rope_score_metric_enabled", False):
        return

    forward_id = getattr(module, "rope_score_metric_forward_id", None)
    last_forward_id = getattr(module, "rope_score_metric_last_forward_id", None)
    if forward_id is not None and forward_id == last_forward_id:
        return

    if query_states_pre_rope.ndim != 4 or key_states_pre_rope.ndim != 4:
        return
    B, H, T, D = query_states_pre_rope.shape
    if key_states_pre_rope.shape != query_states_pre_rope.shape or D % 2 != 0 or T <= 0:
        return

    I = D // 2
    if inv_freq.numel() < I:
        return

    if module.rope_score_S_q.numel() != I or module.rope_score_S_k.numel() != I:
        raise RuntimeError(
            f"rope_score_metric buffer shape mismatch: expected {I}, "
            f"got S_q={module.rope_score_S_q.numel()}, S_k={module.rope_score_S_k.numel()}. "
            "Make sure the metric buffers are initialized for this attention head_dim."
        )
    if module.rope_score_S_q.device != query_states_pre_rope.device or module.rope_score_S_q.dtype != torch.float32:
        module.rope_score_S_q.data = module.rope_score_S_q.data.to(
            device=query_states_pre_rope.device,
            dtype=torch.float32,
        )
    if module.rope_score_S_k.device != query_states_pre_rope.device or module.rope_score_S_k.dtype != torch.float32:
        module.rope_score_S_k.data = module.rope_score_S_k.data.to(
            device=query_states_pre_rope.device,
            dtype=torch.float32,
        )
    if module.rope_score_num_updates.device != query_states_pre_rope.device:
        module.rope_score_num_updates.data = module.rope_score_num_updates.data.to(device=query_states_pre_rope.device)

    M = min(int(getattr(module, "rope_score_metric_num_pairs", 512)), T * T)
    if M <= 0:
        return

    device = query_states_pre_rope.device
    inv_freq = inv_freq[:I].to(device=device)
    m_idx, n_idx = _sample_causal_token_pairs(T, M, device)

    q = query_states_pre_rope.detach()[:, :, m_idx, :]
    k = key_states_pre_rope.detach()[:, :, n_idx, :]

    qx, qy = q[..., :I], q[..., I:]
    kx, ky = k[..., :I], k[..., I:]

    if position_ids is not None:
        delta = position_ids[:, n_idx] - position_ids[:, m_idx]
        theta = delta.to(dtype=inv_freq.dtype)[..., None] * inv_freq[None, None, :]
        c = torch.cos(theta)[:, None, :, :]
        s = torch.sin(theta)[:, None, :, :]
    else:
        delta = n_idx - m_idx
        theta = delta.to(dtype=inv_freq.dtype)[:, None] * inv_freq[None, :]
        c = torch.cos(theta)[None, None, :, :]
        s = torch.sin(theta)[None, None, :, :]

    c = c.to(dtype=q.dtype)
    s = s.to(dtype=q.dtype)

    Rk_x = c * kx - s * ky
    Rk_y = s * kx + c * ky
    u_q = (-qy) * Rk_x + qx * Rk_y

    RJk_x = -c * ky - s * kx
    RJk_y = -s * ky + c * kx
    u_k = qx * RJk_x + qy * RJk_y

    S_q_batch = u_q.float().square().mean(dim=(0, 1, 2))
    S_k_batch = u_k.float().square().mean(dim=(0, 1, 2))

    beta = float(getattr(module, "rope_score_metric_beta", 0.99))
    module.rope_score_S_q.mul_(beta).add_(S_q_batch, alpha=1.0 - beta)
    module.rope_score_S_k.mul_(beta).add_(S_k_batch, alpha=1.0 - beta)
    module.rope_score_num_updates.add_(1)
    module.rope_score_metric_last_forward_id = forward_id


class LlamaMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


import torch
import torch.nn as nn
import math

class LlamaMLP_Factorized(nn.Module):
    """
    LlamaMLP with SVD-based Matrix Factorization.
    Each projection weight W is decomposed into:
       W ~ (B_main @ A_main) + (B_resid @ A_resid)
    
    Dimensions:
       Main path: Input -> r -> Output
       Resid path: Input -> 3r -> Output
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.hidden_act = config.hidden_act
        self.high_rank_rate = config.high_rank_rate
        # 获取 rank 配置，如果没有则默认取 hidden/16 或其他合理值
        # 假设 config 中有 svd_rank，或者你在这里手动指定 r
        self.r = getattr(config, "mlp_svd_rank", 128) 
        self.r_resid =  self.high_rank_rate* self.r
        
        # =================================================================
        # 1. Gate Projection (Hidden -> Intermediate)
        # 原矩阵 W: [Intermediate, Hidden]
        # 分解为: B(Inter, r) @ A(r, Hidden)
        # =================================================================
        # Main Path (Rank r)
        self.gate_main_a = nn.Linear(self.hidden_size, self.r, bias=False)
        self.gate_main_b = nn.Linear(self.r, self.intermediate_size, bias=False)
        # Residual Path (Rank 3r)
        self.gate_resid_a = nn.Linear(self.hidden_size, self.r_resid, bias=False)
        self.gate_resid_b = nn.Linear(self.r_resid, self.intermediate_size, bias=False)

        # =================================================================
        # 2. Up Projection (Hidden -> Intermediate)
        # 同 Gate Proj
        # =================================================================
        self.up_main_a = nn.Linear(self.hidden_size, self.r, bias=False)
        self.up_main_b = nn.Linear(self.r, self.intermediate_size, bias=False)
        self.up_resid_a = nn.Linear(self.hidden_size, self.r_resid, bias=False)
        self.up_resid_b = nn.Linear(self.r_resid, self.intermediate_size, bias=False)

        # =================================================================
        # 3. Down Projection (Intermediate -> Hidden)
        # 原矩阵 W: [Hidden, Intermediate]
        # 注意方向反了，Input 是 Intermediate
        # =================================================================
        self.down_main_a = nn.Linear(self.intermediate_size, self.r, bias=False)
        self.down_main_b = nn.Linear(self.r, self.hidden_size, bias=False)
        self.down_resid_a = nn.Linear(self.intermediate_size, self.r_resid, bias=False)
        self.down_resid_b = nn.Linear(self.r_resid, self.hidden_size, bias=False)

        self.act_fn = ACT2FN[self.hidden_act]

        # 执行 SVD 初始化
        self.reset_parameters()

    def reset_parameters(self):
        """
        对三个逻辑层的权重进行 SVD 初始化分配
        """
        # 初始化 Gate
        self._init_decomposed_layer(
            self.hidden_size, self.intermediate_size,
            self.gate_main_a, self.gate_main_b,
            self.gate_resid_a, self.gate_resid_b
        )
        
        # 初始化 Up
        self._init_decomposed_layer(
            self.hidden_size, self.intermediate_size,
            self.up_main_a, self.up_main_b,
            self.up_resid_a, self.up_resid_b
        )
        
        # 初始化 Down (注意输入输出维度是反的)
        self._init_decomposed_layer(
            self.intermediate_size, self.hidden_size,
            self.down_main_a, self.down_main_b,
            self.down_resid_a, self.down_resid_b
        )

    def _init_decomposed_layer(self, fan_in, fan_out, main_a, main_b, resid_a, resid_b):
        """
        生成一个目标矩阵 W，做 SVD，然后分配给 A 和 B。
        W (fan_out, fan_in) ~ B (fan_out, r) @ A (r, fan_in)
        """
        with torch.no_grad():
            # 1. 生成目标随机矩阵 (模拟标准初始化)
            # 标准 Linear 初始化通常是 U(-k, k) 其中 k = 1/sqrt(in_features)
            # 这里我们用正态分布代替，方便 SVD
            std = 1.0 / math.sqrt(fan_in)
            W_target = torch.randn(fan_out, fan_in, device=main_a.weight.device) * std

            # 2. SVD 分解
            # U: [Out, Out], S: [min], Vh: [In, In]
            U, S, Vh = torch.linalg.svd(W_target, full_matrices=False)
            
            # 3. 分配给 Main (Top-r)
            # 我们需要 B @ A = U * S * Vh
            # 平衡分配 S 的平方根给两边，利于训练稳定
            # A_weight shape: [r, In]  <- 对应 Vh 的前 r 行
            # B_weight shape: [Out, r] <- 对应 U 的前 r 列
            
            r = self.r
            r_res = self.r_resid
            
            # --- Main Component ---
            U_r = U[:, :r]
            S_r = torch.diag(torch.sqrt(S[:r]))
            Vh_r = Vh[:r, :]
            
            # A = S^0.5 * Vh  (shape: r, In)
            main_a.weight.data.copy_(S_r @ Vh_r)
            # B = U * S^0.5   (shape: Out, r)
            main_b.weight.data.copy_(U_r @ S_r)
            
            # --- Residual Component (Next 3r) ---
            # 如果 SVD 分解出的秩不足 r + 3r，需要填充 0 或噪声
            valid_rank = S.shape[0]
            start_idx = r
            end_idx = min(start_idx + r_res, valid_rank)
            
            if start_idx < end_idx:
                U_res = U[:, start_idx:end_idx]
                S_res = torch.diag(torch.sqrt(S[start_idx:end_idx]))
                Vh_res = Vh[start_idx:end_idx, :]
                
                # 计算实际能填充的数据
                actual_res_rank = end_idx - start_idx
                
                # 赋值 (注意如果秩不足，只填充部分，其余保持 0 或极小随机数)
                # 先清零
                resid_a.weight.data.zero_()
                resid_b.weight.data.zero_()
                
                resid_a.weight.data[:actual_res_rank, :].copy_(S_res @ Vh_res)
                resid_b.weight.data[:, :actual_res_rank].copy_(U_res @ S_res)
                
                # 如果你想给剩余的空位添加微小噪声防止梯度消失：
                if actual_res_rank < r_res:
                    resid_a.weight.data[actual_res_rank:, :].normal_(0, 1e-4)
                    resid_b.weight.data[:, actual_res_rank:].normal_(0, 1e-4)
            else:
                # 这种情况很少见，除非 hidden_size 极小
                resid_a.weight.data.normal_(0, 1e-4)
                resid_b.weight.data.normal_(0, 1e-4)

    def forward(self, x):
        # x: [batch, seq, hidden_size]
        
        # -----------------------------------------------------------
        # 计算 Gate: (Main_Path + Resid_Path)
        # -----------------------------------------------------------
        # Main: x -> A -> B
        gate_main = self.gate_main_b(self.gate_main_a(x))
        # Resid: x -> A -> B
        gate_resid = self.gate_resid_b(self.gate_resid_a(x))
        # Sum
        gate_out = gate_main + gate_resid
        
        # -----------------------------------------------------------
        # 计算 Up: (Main_Path + Resid_Path)
        # -----------------------------------------------------------
        up_main = self.up_main_b(self.up_main_a(x))
        up_resid = self.up_resid_b(self.up_resid_a(x))
        up_out = up_main + up_resid
        
        # -----------------------------------------------------------
        # 激活与融合
        # -----------------------------------------------------------
        intermediate = self.act_fn(gate_out) * up_out
        
        # -----------------------------------------------------------
        # 计算 Down: (Main_Path + Resid_Path)
        # -----------------------------------------------------------
        down_main = self.down_main_b(self.down_main_a(intermediate))
        down_resid = self.down_resid_b(self.down_resid_a(intermediate))
        
        output = down_main + down_resid
        
        return output
    
class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.max_position_embeddings = config.max_position_embeddings

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.rotary_emb = LlamaRotaryEmbedding(self.head_dim, max_position_embeddings=self.max_position_embeddings)
        _init_rope_score_metric_buffers(self, self.head_dim)

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]
        _maybe_update_rope_score_metric(
            self,
            query_states,
            key_states,
            self.rotary_emb.inv_freq,
            position_ids,
        )
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
        # [bsz, nh, t, hd]

        if past_key_value is not None:
            # reuse k, v, self_attention
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        past_key_value = (key_states, value_states) if use_cache else None

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )

        # WARNING: padding mask is ignored, causal is always applied
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states, key_states, value_states, dropout_p=0.0, is_causal=True,
        )

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value

class LlamaAttention_WQK(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.max_position_embeddings = config.max_position_embeddings
        
        # 新增：指定 SVD 保留的秩 r (如果没有在 config 中定义，默认取 head_dim)
        # 你可以在 config 中添加 svd_rank 属性
        self.svd_rank = getattr(config, "svd_rank", self.head_dim)
        self.high_rank_rate = config.high_rank_rate

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
            
        # =================================================================
        # 修改 1: 将 Q 和 K 改为 nn.Parameter，形状为 [n_head, head_dim, hidden]
        # =================================================================
        self.q_proj_weight = nn.Parameter(
            torch.empty(self.num_heads, self.svd_rank, self.hidden_size)
        )
        self.k_proj_weight = nn.Parameter(
            torch.empty(self.num_heads, self.svd_rank, self.hidden_size)
        )
        
        self.u_proj_weight = nn.Parameter(
            torch.empty(self.num_heads, (self.high_rank_rate - 1) * self.svd_rank, self.hidden_size)
        )
        self.v_proj_weight = nn.Parameter(
            torch.empty(self.num_heads, (self.high_rank_rate - 1) * self.svd_rank, self.hidden_size)
        )
        # V 和 O 保持原样 (或者根据你的需求也可以类似修改，这里暂按原样)
        self.v_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        
        self.rotary_emb = LlamaRotaryEmbedding(self.head_dim, max_position_embeddings=self.max_position_embeddings)
        _init_rope_score_metric_buffers(self, self.head_dim)
        
        # 执行自定义初始化
        self.reset_parameters()

    def reset_parameters(self):
        """
        执行 SVD 低秩初始化
        """
        # 初始化 V 和 O (标准初始化)
        nn.init.xavier_normal_(self.v_proj.weight)
        nn.init.xavier_normal_(self.o_proj.weight)
        
        # =================================================================
        # 修改 2: SVD 初始化逻辑
        # 先初始化一个 W (n_head*head_dim, hidden)，做 SVD，取前 r 维
        # =================================================================
        self._init_qk_jointly()

    def _init_qk_jointly(self):
        """
        按照用户要求：
        1. 构造 N_h 个 HxH 的随机矩阵 W_temp。
        2. 对每个 W_temp 执行 SVD 分解，截断到秩 r。
        3. W_Q 赋值为 U * S^(1/2) 的前 D_h 行。
        4. W_K 赋值为 S^(1/2) * Vh 的前 D_h 行。
        """
        # 必须在初始化时关闭梯度计算
        with torch.no_grad():
            
            # --- 1. 构造 N_h x H x H 的随机矩阵 ---
            # W_temp 代表我们想要近似的 N_h 个 H x H 的潜在交互矩阵
            W_list = [
                torch.randn(self.hidden_size, self.hidden_size, 
                            device=self.q_proj_weight.device) * 0.02 
                for _ in range(self.num_heads)
            ]
            W_temp = torch.stack(W_list)  # shape: [N_h, H, H]
            
            # 初始化用于存放结果的张量
            q_update = torch.zeros_like(self.q_proj_weight, dtype=torch.float32) # [N_h, D_h, H]
            k_update = torch.zeros_like(self.k_proj_weight, dtype=torch.float32) # [N_h, D_h, H]
            u_update = torch.zeros_like(self.u_proj_weight, dtype=torch.float32) # [N_h, D_h, H]
            v_update = torch.zeros_like(self.v_proj_weight, dtype=torch.float32) # [N_h, D_h, H]
            r = self.svd_rank
            high_rank_rate = self.high_rank_rate
            for i in range(self.num_heads):
                W_i = W_temp[i]
                
                # --- 2. SVD 分解 ---
                U, S, Vh = torch.linalg.svd(W_i, full_matrices=False) # U, Vh 都是 HxH
                
                # --- 3. 截断和 Sqrt ---
                U_r = U[:, :r]       # H x r
                S_sqrt = torch.sqrt(S[:r])
                Vh_r = Vh[:r, :]     # r x H
                # --- 4. Q/K 初始化值计算 ---
                # Q_init_H: [H, r] @ [r, r] -> [H, r] (代表 Hidden Space 的分解)
                Q_init_H = U_r @ torch.diag(S_sqrt) 
                # K_init_H: [r, r] @ [r, H] -> [r, H]
                K_init_r = torch.diag(S_sqrt) @ Vh_r
                q_update[i] = Q_init_H.T
                k_update[i] = K_init_r

                U_high = U[:, r:high_rank_rate*r]       # H x r
                S_sqrt_high = torch.sqrt(S[r:high_rank_rate*r])
                Vh_high = Vh[r:high_rank_rate*r, :]   
                
                U_init_H = U_high @ torch.diag(S_sqrt_high) 
                # K_init_H: [r, r] @ [r, H] -> [r, H]
                V_init_r = torch.diag(S_sqrt_high) @ Vh_high
                u_update[i] = U_init_H.T
                v_update[i] = V_init_r

            self.q_proj_weight.data.copy_(q_update.to(self.q_proj_weight.dtype))
            self.k_proj_weight.data.copy_(k_update.to(self.k_proj_weight.dtype))
            self.u_proj_weight.data.copy_(u_update.to(self.u_proj_weight.dtype))
            self.v_proj_weight.data.copy_(v_update.to(self.v_proj_weight.dtype))

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        # =================================================================
        # 修改 3: 使用 einsum 进行投影，适配 [head, dim, hidden] 形状
        # x: [batch, seq, hidden]
        # W: [head, dim, hidden]
        # out: [batch, seq, head, dim] -> transpose -> [batch, head, seq, dim]
        # =================================================================
        combined_q_weight = torch.cat(
            [self.q_proj_weight, self.u_proj_weight], 
            dim=1 # 在 Head 维度之后 (第二个维度) 进行拼接
        )
        # 计算 Query
        # 公式: B(atch) S(eq) H(idden), N(head) D(im) H(idden) -> B S N D
        query_states = torch.einsum("bsh, ndh -> bsnd", hidden_states, combined_q_weight)
        query_states = query_states.transpose(1, 2) # [bsz, num_heads, q_len, head_dim]
        
        # 计算 Key
        combined_k_weight = torch.cat(
            [self.k_proj_weight, self.v_proj_weight], 
            dim=1 # 在 Head 维度之后 (第二个维度) 进行拼接
        )
        key_states = torch.einsum("bsh, ndh -> bsnd", hidden_states, combined_k_weight)
        key_states = key_states.transpose(1, 2)     # [bsz, num_heads, q_len, head_dim]
        
        # Value 还是由 nn.Linear 计算，保持原逻辑
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 下面的逻辑保持不变
        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]
        
        _maybe_update_rope_score_metric(
            self,
            query_states,
            key_states,
            self.rotary_emb.inv_freq,
            position_ids,
        )
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            # reuse k, v, self_attention
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        past_key_value = (key_states, value_states) if use_cache else None

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )

        # 
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states, key_states, value_states, dropout_p=0.0, is_causal=True,
        )

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value
    

class LlamaAttention_WQK_Standard_Init(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.max_position_embeddings = config.max_position_embeddings
        
        # 新增：指定 SVD 保留的秩 r (如果没有在 config 中定义，默认取 head_dim)
        # 你可以在 config 中添加 svd_rank 属性
        self.svd_rank = getattr(config, "svd_rank", self.head_dim)
        self.high_rank_rate = config.high_rank_rate

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
            
        # =================================================================
        # 修改 1: 将 Q 和 K 改为 nn.Parameter，形状为 [n_head, head_dim, hidden]
        # =================================================================
        self.q_proj_weight = nn.Parameter(
            torch.empty(self.num_heads, self.svd_rank, self.hidden_size)
        )
        self.k_proj_weight = nn.Parameter(
            torch.empty(self.num_heads, self.svd_rank, self.hidden_size)
        )
        
        self.u_proj_weight = nn.Parameter(
            torch.empty(self.num_heads, int(self.high_rank_rate - 1) * self.svd_rank, self.hidden_size)
        )
        self.v_proj_weight = nn.Parameter(
            torch.empty(self.num_heads, int(self.high_rank_rate - 1) * self.svd_rank, self.hidden_size)
        )
        # V 和 O 保持原样 (或者根据你的需求也可以类似修改，这里暂按原样)
        self.v_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        
        self.rotary_emb = LlamaRotaryEmbedding(self.head_dim, max_position_embeddings=self.max_position_embeddings)
        _init_rope_score_metric_buffers(self, self.head_dim)
        
        # 执行自定义初始化
        self.aligned_initialization()
    
    def aligned_initialization(self):
        """
        此函数用于将你的拆分参数初始化得与标准 nn.Linear 完全一致。
        """
        # 1. 计算完整的 head_dim
        # 根据你的代码: low_dim = svd_rank, high_dim = (high_rank_rate - 1) * svd_rank
        low_dim = self.svd_rank
        high_dim = (self.high_rank_rate - 1) * self.svd_rank
        total_head_dim = low_dim + high_dim
        
        # 校验一下维度是否对齐
        assert total_head_dim == self.head_dim, \
            f"拆分维度之和 ({total_head_dim}) 必须等于标准 Attention 的 head_dim ({self.head_dim})"

        # ==========================
        # 初始化 Q 部分 (Q_low + Q_high/U)
        # ==========================
        
        # A. 创建一个模拟标准 nn.Linear(hidden_size, num_heads * head_dim) 的权重的张量
        # Shape: [Out_features, In_features] -> [num_heads * head_dim, hidden_size]
        full_q_weight = torch.empty(self.num_heads * total_head_dim, self.hidden_size)
        
        # B. 使用 nn.Linear 的默认初始化逻辑
        # PyTorch Linear 默认初始化范围是 [-std, std], 其中 std = 1 / sqrt(fan_in)
        nn.init.kaiming_uniform_(full_q_weight, a=math.sqrt(5))
        
        # 如果你想 100% 复刻 nn.Linear 的 reset_parameters 行为（有时候是 uniform）：
        # stdv = 1.0 / math.sqrt(self.hidden_size)
        # full_q_weight.data.uniform_(-stdv, stdv)

        # C. Reshape 以便切割: [num_heads, head_dim, hidden_size]
        full_q_reshaped = full_q_weight.view(self.num_heads, total_head_dim, self.hidden_size)

        # D. 切割并赋值
        # Q Low-Rank 部分 (取前 svd_rank 维)
        self.q_proj_weight.data.copy_(full_q_reshaped[:, :low_dim, :])
        
        # Q High-Rank (U) 部分 (取剩余维度)
        self.u_proj_weight.data.copy_(full_q_reshaped[:, low_dim:, :])

        # ==========================
        # 初始化 K 部分 (K_low + K_high/V_high)
        # ==========================
        
        # A. 创建完整 K 张量
        full_k_weight = torch.empty(self.num_heads * total_head_dim, self.hidden_size)
        
        # B. 标准初始化
        nn.init.kaiming_uniform_(full_k_weight, a=math.sqrt(5))
        # 或者: full_k_weight.data.uniform_(-stdv, stdv)
        
        # C. Reshape
        full_k_reshaped = full_k_weight.view(self.num_heads, total_head_dim, self.hidden_size)
        
        # D. 切割并赋值
        # K Low-Rank 部分
        self.k_proj_weight.data.copy_(full_k_reshaped[:, :low_dim, :])
        
        # K High-Rank (V_weight) 部分
        self.v_proj_weight.data.copy_(full_k_reshaped[:, low_dim:, :])

        print("Initialization Finish.")
        

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        # =================================================================
        # 修改 3: 使用 einsum 进行投影，适配 [head, dim, hidden] 形状
        # x: [batch, seq, hidden]
        # W: [head, dim, hidden]
        # out: [batch, seq, head, dim] -> transpose -> [batch, head, seq, dim]
        # =================================================================
        combined_q_weight = torch.cat(
            [self.q_proj_weight, self.u_proj_weight], 
            dim=1 # 在 Head 维度之后 (第二个维度) 进行拼接
        )
        # 计算 Query
        # 公式: B(atch) S(eq) H(idden), N(head) D(im) H(idden) -> B S N D
        # 获取维度信息
        b, s, h = hidden_states.shape
        n, d, _ = combined_q_weight.shape

        # 1. 变形权重：将 (n, d, h) -> (n*d, h)
        # F.linear 要求权重形状为 (out_features, in_features)
        q_weight_reshaped = combined_q_weight.view(n * d, h)

        # 2. 执行线性变换
        # 输入: (b, s, h), 权重: (n*d, h) -> 输出: (b, s, n*d)
        q_output_flat = F.linear(hidden_states, q_weight_reshaped)

        # 3. 恢复输出形状
        # (b, s, n*d) -> (b, s, n, d)
        query_states = q_output_flat.view(b, s, n, d)
        #query_states = torch.einsum("bsh, ndh -> bsnd", hidden_states, combined_q_weight)
        query_states = query_states.transpose(1, 2) # [bsz, num_heads, q_len, head_dim]
        
        # 计算 Key
        combined_k_weight = torch.cat(
            [self.k_proj_weight, self.v_proj_weight], 
            dim=1 # 在 Head 维度之后 (第二个维度) 进行拼接
        )

        b, s, h = hidden_states.shape
        n, d, _ = combined_k_weight.shape

        # 1. 变形权重：将 (n, d, h) -> (n*d, h)
        # F.linear 要求权重形状为 (out_features, in_features)
        k_weight_reshaped = combined_k_weight.view(n * d, h)

        # 2. 执行线性变换
        # 输入: (b, s, h), 权重: (n*d, h) -> 输出: (b, s, n*d)
        k_output_flat = F.linear(hidden_states, k_weight_reshaped)

        # 3. 恢复输出形状
        # (b, s, n*d) -> (b, s, n, d)
        key_states = k_output_flat.view(b, s, n, d)
        #key_states = torch.einsum("bsh, ndh -> bsnd", hidden_states, combined_k_weight)
        key_states = key_states.transpose(1, 2)     # [bsz, num_heads, q_len, head_dim]
        
        # Value 还是由 nn.Linear 计算，保持原逻辑
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 下面的逻辑保持不变
        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]
        
        _maybe_update_rope_score_metric(
            self,
            query_states,
            key_states,
            self.rotary_emb.inv_freq,
            position_ids,
        )
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            # reuse k, v, self_attention
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        past_key_value = (key_states, value_states) if use_cache else None

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )

        # 
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states, key_states, value_states, dropout_p=0.0, is_causal=True,
        )

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value
    
class LlamaDecoderLayer(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.optimizer_type = config.optimizer_type
        if self.optimizer_type == "standard":
            self.self_attn = LlamaAttention(config=config)
        elif self.optimizer_type == "lowrank":
            self.self_attn = LlamaAttention_WQK(config=config)
        elif self.optimizer_type == "lowrank_standard_init":
            self.self_attn = LlamaAttention_WQK_Standard_Init(config=config)

        self.mlp = LlamaMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        # self.mlp = LlamaMLP_Factorized(config=config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs


LLAMA_START_DOCSTRING = r"""
    This model inherits from [`PreTrainedModel`]. Check the superclass documentation for the generic methods the
    library implements for all its model (such as downloading or saving, resizing the input embeddings, pruning heads
    etc.)

    This model is also a PyTorch [torch.nn.Module](https://pytorch.org/docs/stable/nn.html#torch.nn.Module) subclass.
    Use it as a regular PyTorch Module and refer to the PyTorch documentation for all matter related to general usage
    and behavior.

    Parameters:
        config ([`LlamaConfig`]):
            Model configuration class with all the parameters of the model. Initializing with a config file does not
            load the weights associated with the model, only the configuration. Check out the
            [`~PreTrainedModel.from_pretrained`] method to load the model weights.
"""


@add_start_docstrings(
    "The bare LLaMA Model outputting raw hidden-states without any specific head on top.",
    LLAMA_START_DOCSTRING,
)
class LlamaPreTrainedModel(PreTrainedModel):
    config_class = LlamaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LlamaDecoderLayer"]
    _keys_to_ignore_on_load_unexpected = [r"decoder\.version"]

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def _set_gradient_checkpointing(self, module, value=False):
        if isinstance(module, LlamaModel):
            module.gradient_checkpointing = value


LLAMA_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you provide
            it.

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            [What are input IDs?](../glossary#input-ids)
        attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.

            [What are attention masks?](../glossary#attention-mask)

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            If `past_key_values` is used, optionally only the last `decoder_input_ids` have to be input (see
            `past_key_values`).

            If you want to change padding behavior, you should read [`modeling_opt._prepare_decoder_attention_mask`]
            and modify to your needs. See diagram 1 in [the paper](https://arxiv.org/abs/1910.13461) for more
            information on the default strategy.

            - 1 indicates the head is **not masked**,
            - 0 indicates the head is **masked**.
        position_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Indices of positions of each input sequence tokens in the position embeddings. Selected in the range `[0,
            config.n_positions - 1]`.

            [What are position IDs?](../glossary#position-ids)
        past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
            Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of shape
            `(batch_size, num_heads, sequence_length, embed_size_per_head)`) and 2 additional tensors of shape
            `(batch_size, num_heads, encoder_sequence_length, embed_size_per_head)`.

            Contains pre-computed hidden-states (key and values in the self-attention blocks and in the cross-attention
            blocks) that can be used (see `past_key_values` input) to speed up sequential decoding.

            If `past_key_values` are used, the user can optionally input only the last `decoder_input_ids` (those that
            don't have their past key value states given to this model) of shape `(batch_size, 1)` instead of all
            `decoder_input_ids` of shape `(batch_size, sequence_length)`.
        inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
            Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation. This
            is useful if you want more control over how to convert `input_ids` indices into associated vectors than the
            model's internal embedding lookup matrix.
        use_cache (`bool`, *optional*):
            If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding (see
            `past_key_values`).
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under returned
            tensors for more detail.
        output_hidden_states (`bool`, *optional*):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors for
            more detail.
        return_dict (`bool`, *optional*):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
"""


@add_start_docstrings(
    "The bare LLaMA Model outputting raw hidden-states without any specific head on top.",
    LLAMA_START_DOCSTRING,
)
class LlamaModel(LlamaPreTrainedModel):
    """
    Transformer decoder consisting of *config.num_hidden_layers* layers. Each layer is a [`LlamaDecoderLayer`]

    Args:
        config: LlamaConfig
    """

    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([LlamaDecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    # Copied from transformers.models.bart.modeling_bart.BartDecoder._prepare_decoder_attention_mask
    def _prepare_decoder_attention_mask(self, attention_mask, input_shape, inputs_embeds, past_key_values_length):
        # create causal mask
        # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
        combined_attention_mask = None
        if input_shape[-1] > 1:
            combined_attention_mask = _make_causal_mask(
                input_shape,
                inputs_embeds.dtype,
                device=inputs_embeds.device,
                past_key_values_length=past_key_values_length,
            )

        if attention_mask is not None:
            # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
            expanded_attn_mask = _expand_mask(attention_mask, inputs_embeds.dtype, tgt_len=input_shape[-1]).to(
                inputs_embeds.device
            )
            combined_attention_mask = (
                expanded_attn_mask if combined_attention_mask is None else expanded_attn_mask + combined_attention_mask
            )

        return combined_attention_mask

    @add_start_docstrings_to_model_forward(LLAMA_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # retrieve input_ids and inputs_embeds
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape
        elif inputs_embeds is not None:
            batch_size, seq_length, _ = inputs_embeds.shape
        else:
            raise ValueError("You have to specify either decoder_input_ids or decoder_inputs_embeds")

        seq_length_with_past = seq_length
        past_key_values_length = 0

        if past_key_values is not None:
            past_key_values_length = past_key_values[0][0].shape[2]
            seq_length_with_past = seq_length_with_past + past_key_values_length

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
            )
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        else:
            position_ids = position_ids.view(-1, seq_length).long()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        # embed positions
        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, seq_length_with_past), dtype=torch.bool, device=inputs_embeds.device
            )
        attention_mask = self._prepare_decoder_attention_mask(
            attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
        )

        hidden_states = inputs_embeds

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = () if use_cache else None

        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            past_key_value = past_key_values[idx] if past_key_values is not None else None

            if self.gradient_checkpointing and self.training:

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        # None for past_key_value
                        return module(*inputs, output_attentions, None)

                    return custom_forward

                layer_outputs = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(decoder_layer),
                    hidden_states,
                    attention_mask,
                    position_ids,
                    None,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache += (layer_outputs[2 if output_attentions else 1],)

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None
        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class LlamaForCausalLM(LlamaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaModel(config)

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    @add_start_docstrings_to_model_forward(LLAMA_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:

        Example:

        ```python
        >>> from transformers import AutoTokenizer, LlamaForCausalLM

        >>> model = LlamaForCausalLM.from_pretrained(PATH_TO_CONVERTED_WEIGHTS)
        >>> tokenizer = AutoTokenizer.from_pretrained(PATH_TO_CONVERTED_TOKENIZER)

        >>> prompt = "Hey, are you consciours? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you consciours? Can you talk to me?\nI'm not consciours, but I can talk to you."
        ```"""

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # NOTE: big optimization could be done here (?)
            # maybe the copy operation that you saw in the debugger was happening here

            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values:
            input_ids = input_ids[:, -1:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -1].unsqueeze(-1)

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        return model_inputs

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (tuple(past_state.index_select(0, beam_idx) for past_state in layer_past),)
        return reordered_past


@add_start_docstrings(
    """
    The LLaMa Model transformer with a sequence classification head on top (linear layer).

    [`LlamaForSequenceClassification`] uses the last token in order to do the classification, as other causal models
    (e.g. GPT-2) do.

    Since it does classification on the last token, it requires to know the position of the last token. If a
    `pad_token_id` is defined in the configuration, it finds the last token that is not a padding token in each row. If
    no `pad_token_id` is defined, it simply takes the last value in each row of the batch. Since it cannot guess the
    padding tokens when `inputs_embeds` are passed instead of `input_ids`, it does the same (take the last value in
    each row of the batch).
    """,
    LLAMA_START_DOCSTRING,
)
class LlamaForSequenceClassification(LlamaPreTrainedModel):
    _keys_to_ignore_on_load_missing = [r"lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = LlamaModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    @add_start_docstrings_to_model_forward(LLAMA_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, SequenceClassifierOutputWithPast]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the sequence classification/regression loss. Indices should be in `[0, ...,
            config.num_labels - 1]`. If `config.num_labels == 1` a regression loss is computed (Mean-Square loss), If
            `config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        transformer_outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = transformer_outputs[0]
        logits = self.score(hidden_states)

        if input_ids is not None:
            batch_size = input_ids.shape[0]
        else:
            batch_size = inputs_embeds.shape[0]

        if self.config.pad_token_id is None and batch_size != 1:
            raise ValueError("Cannot handle batch sizes > 1 if no padding token is defined.")
        if self.config.pad_token_id is None:
            sequence_lengths = -1
        else:
            if input_ids is not None:
                sequence_lengths = (torch.ne(input_ids, self.config.pad_token_id).sum(-1) - 1).to(logits.device)
            else:
                sequence_lengths = -1

        pooled_logits = logits[torch.arange(batch_size, device=logits.device), sequence_lengths]

        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss_fct = MSELoss()
                if self.num_labels == 1:
                    loss = loss_fct(pooled_logits.squeeze(), labels.squeeze())
                else:
                    loss = loss_fct(pooled_logits, labels)
            elif self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(pooled_logits.view(-1, self.num_labels), labels.view(-1))
            elif self.config.problem_type == "multi_label_classification":
                loss_fct = BCEWithLogitsLoss()
                loss = loss_fct(pooled_logits, labels)
        if not return_dict:
            output = (pooled_logits,) + transformer_outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutputWithPast(
            loss=loss,
            logits=pooled_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )
