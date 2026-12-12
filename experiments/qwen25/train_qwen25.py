#!/usr/bin/env python3
"""Qwen2.5-only preflight followed by the frozen shared training loop."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import sys


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def install_qwen25_rope_fp32_patch() -> None:
    """Keep Qwen2's RoPE inverse frequency FP32 across model.to(BF16).

    The shared trainer converts the whole HF model to BF16. Module.to also
    converts registered buffers, including Qwen2RotaryEmbedding.inv_freq.
    Its forward later calls .float(), which cannot recover rounded values.
    This patch is process-local to the isolated Qwen2.5 entrypoint.
    """
    import torch
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

    if getattr(Qwen2RotaryEmbedding, "_qwen25_fp32_patched", False):
        return
    original_apply = Qwen2RotaryEmbedding._apply
    original_forward = Qwen2RotaryEmbedding.forward

    def apply_preserving_fp32(self, fn):
        saved = self.inv_freq.detach().to(dtype=torch.float32).clone()
        result = original_apply(self, fn)
        self.inv_freq = saved.to(device=self.inv_freq.device)
        if self.inv_freq.dtype != torch.float32:
            raise RuntimeError("Qwen2 RoPE inverse frequency lost FP32 precision.")
        return result

    def forward_requiring_fp32(self, x, position_ids):
        if self.inv_freq.dtype != torch.float32:
            raise RuntimeError("Qwen2 RoPE inverse frequency must remain FP32.")
        return original_forward(self, x, position_ids)

    Qwen2RotaryEmbedding._apply = apply_preserving_fp32
    Qwen2RotaryEmbedding.forward = forward_requiring_fp32
    Qwen2RotaryEmbedding._qwen25_original_forward = original_forward
    Qwen2RotaryEmbedding._qwen25_fp32_patched = True


def validate_qwen25(args) -> dict[str, object]:
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    from mem_eff_pt.eff_pretraining.c4_data import resolve_local_tokenizer_snapshot
    from mem_eff_pt.pt_scale.rope_layout import resolve_rope_projection_layout

    config_path = (PROJECT_ROOT / "experiments/qwen25/configs/qwen2_5_0_5b_base.json").resolve()
    if Path(args.model_config).resolve() != config_path or not args.use_hf_model:
        raise ValueError("Qwen2.5 must use its pinned local HF model config.")
    config = AutoConfig.from_pretrained(config_path, local_files_only=True)
    expected = {
        "model_type": "qwen2",
        "hidden_size": 896,
        "intermediate_size": 4864,
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "vocab_size": 151936,
        "max_position_embeddings": 32768,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": True,
        "eos_token_id": 151643,
    }
    for key, value in expected.items():
        if getattr(config, key, None) != value:
            raise ValueError(f"Qwen2.5 model config mismatch: {key}")
    layout = resolve_rope_projection_layout(config)
    if (layout.query_heads, layout.key_value_heads, layout.head_dim) != (14, 2, 64):
        raise ValueError("Qwen2.5 GQA/RoPE head layout mismatch.")
    if args.max_length > config.max_position_embeddings:
        raise ValueError("Training sequence length exceeds model RoPE context.")
    if not math.isclose(args.pa_rope_base, config.rope_theta, rel_tol=0, abs_tol=0):
        raise ValueError("PA RoPE base differs from the model.")
    if args.pa_rope_pairing != "llama":
        raise ValueError("Qwen2 rotate_half requires half-split RoPE pairing.")
    if args.optimizer not in {"pa_adamw", "pa_muon", "muon"}:
        raise ValueError("Use implementation-matched PA optimizer engines.")
    if args.pa_apply_to not in {"none", "qk"}:
        raise ValueError("Qwen2.5 comparison requires PA on neither or both Q/K projections.")

    tokenizer_facts = None
    if not args.synthetic_dataset:
        if not args.dataset_path or not args.dataset_manifest or not args.tokenizer_manifest:
            raise ValueError("Qwen2.5 training requires local C4 and a verified tokenizer.")
        if args.tokenizer_repo_id != "Qwen/Qwen2.5-0.5B":
            raise ValueError("Training must use the Qwen2.5 Base tokenizer.")
        if args.tokenizer_revision != "060db6499f32faf8b98477b0a26969ef7d8b9987":
            raise ValueError("Qwen2.5 tokenizer revision mismatch.")
        tokenizer_root, metadata = resolve_local_tokenizer_snapshot(
            args.tokenizer_name_or_path,
            args.tokenizer_manifest,
            expected_repo_id=args.tokenizer_repo_id,
            expected_revision=args.tokenizer_revision,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_root, use_fast=True, local_files_only=True
        )
        if not tokenizer.is_fast or tokenizer.padding_side != "right":
            raise ValueError("Qwen2.5 C4 training requires a right-padding fast tokenizer.")
        if tokenizer.eos_token_id != 151643 or tokenizer.pad_token_id != 151643:
            raise ValueError("Qwen2.5 Base tokenizer EOS/PAD mismatch.")
        if tokenizer.bos_token_id is not None:
            raise ValueError("Qwen2.5 Base tokenizer must not prepend BOS.")
        max_id = max(tokenizer.get_vocab().values())
        if max_id >= config.vocab_size:
            raise ValueError(f"Tokenizer ID {max_id} exceeds Qwen2.5 vocab.")
        tokenizer_facts = {
            "repo_id": args.tokenizer_repo_id,
            "revision": args.tokenizer_revision,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "max_token_id": max_id,
            "manifest_sha256": metadata["tokenizer_manifest_sha256"],
        }

    # Qwen2's HF rotary must form the phase in FP32 under BF16 autocast.
    source = inspect.getsource(Qwen2RotaryEmbedding._qwen25_original_forward)
    if "float32" not in source or "autocast" not in source:
        raise RuntimeError("Installed Qwen2 rotary lacks the audited FP32 phase path.")
    positions = torch.tensor([[0, 1, 127, 32767]], dtype=torch.long)
    rotary = Qwen2RotaryEmbedding(config=config).to(dtype=torch.bfloat16)
    if rotary.inv_freq.dtype != torch.float32:
        raise RuntimeError("BF16 model conversion quantized the Qwen2 RoPE frequencies.")
    x = torch.zeros((1, 1, 4, layout.head_dim), dtype=torch.bfloat16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        cos, sin = rotary(x, positions)
    inv_freq = 1.0 / (
        config.rope_theta
        ** (torch.arange(0, layout.head_dim, 2, dtype=torch.float32) / layout.head_dim)
    )
    frequency = positions.float().unsqueeze(-1) * inv_freq
    phase = torch.cat((frequency, frequency), dim=-1)
    expected_cos = phase.cos().to(dtype=torch.bfloat16)
    expected_sin = phase.sin().to(dtype=torch.bfloat16)
    if not (torch.allclose(cos, expected_cos, atol=0.008, rtol=0)
            and torch.allclose(sin, expected_sin, atol=0.008, rtol=0)):
        raise RuntimeError("Qwen2 rotary differs from the FP32 phase reference.")
    return {
        "model_type": "qwen2",
        "query_heads": layout.query_heads,
        "key_value_heads": layout.key_value_heads,
        "head_dim": layout.head_dim,
        "rope_theta": config.rope_theta,
        "rope_phase_dtype": "float32",
        "rope_output_dtype": str(cos.dtype),
        "rope_inv_freq_dtype_after_bf16_model_conversion": str(rotary.inv_freq.dtype),
        "tokenizer": tokenizer_facts,
    }


def main() -> None:
    import torchrun_main_DDP as trainer

    if Path(trainer.__file__).resolve().parent != PROJECT_ROOT:
        raise RuntimeError("Shared trainer imported outside the Qwen2.5 code snapshot.")
    install_qwen25_rope_fp32_patch()
    args = trainer.parse_args(None)
    facts = validate_qwen25(args)
    print("QWEN25_PREFLIGHT " + json.dumps(facts, sort_keys=True), flush=True)
    trainer.main(args)


if __name__ == "__main__":
    main()
