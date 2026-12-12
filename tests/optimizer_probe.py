"""Deterministic CPU optimizer probe for source/release comparison."""

import argparse
from pathlib import Path
import sys
import tempfile

import torch
import torch.distributed as dist


def options(parse_args, method, mapping="position_energy_lf_raw", apply_to="qk", dtype="float32"):
    return parse_args([
        "--model_config", "configs/llama_130m.json", "--batch_size", "2",
        "--total_batch_size", "2", "--synthetic_dataset", "--optimizer", method,
        "--dtype", dtype, "--lr", "0.001", "--adam_lr", "0.0002",
        "--weight_decay", "0.1", "--adam_beta_1", "0.9", "--adam_beta_2", "0.95",
        "--muon_implementation", "local", "--momentum", "0.95",
        "--pa_muon_matrix_lr", "0.001", "--pa_muon_qk_lr", "0.001",
        "--pa_muon_nonmatrix_lr", "0.0002", "--pa_muon_adjust_lr_fn", "original",
        "--pa_apply_to", apply_to, "--pa_lambda_map", mapping,
        "--pa_position_kappa", "35", "--pa_theta_clip", "0", "--pa_scale_clip", "0",
        "--pa_adamw_decay_order", "pa_then_decay", "--pa_muon_decay_order", "pa_then_decay",
    ])


def tiny_model(num_hidden_layers=1):
    from transformers import LlamaConfig
    from mem_eff_pt.eff_pretraining.modeling_llama import LlamaForCausalLM

    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=num_hidden_layers, num_attention_heads=2,
                         num_key_value_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    config.optimizer_type = "standard"
    config.svd_rank = 2
    config.high_rank_rate = 2
    return LlamaForCausalLM(config)


def probe(project_root):
    sys.path.insert(0, str(Path(project_root).resolve()))
    from mem_eff_pt.utils.args import parse_args
    from mem_eff_pt.utils.train_utils import build_optimizer

    torch.set_num_threads(1)
    outputs = {}
    with tempfile.TemporaryDirectory() as directory:
        dist.init_process_group("gloo", init_method=f"file://{directory}/store", rank=0, world_size=1)
        try:
            for dtype in ("float32", "bfloat16"):
                for method in ("adamw", "pa_adamw", "muon", "pa_muon"):
                    maps = ("position_energy_lf_raw", "log_clip") if method.startswith("pa_") else ("position_energy_lf_raw",)
                    for mapping in maps:
                        torch.manual_seed(42)
                        model = tiny_model().to(dtype=getattr(torch, dtype))
                        optimizer = build_optimizer(model, list(model.parameters()), options(parse_args, method, mapping, dtype=dtype))
                        trajectory = []
                        for _ in range(5):
                            for parameter in model.parameters():
                                parameter.grad = torch.randn_like(parameter)
                            optimizer.step()
                            trajectory.append({name: p.detach().clone() for name, p in model.named_parameters()})
                            optimizer.zero_grad(set_to_none=True)
                        outputs[f"{dtype}/{method}/{mapping}"] = trajectory
        finally:
            dist.destroy_process_group()
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.save(probe(args.project_root), args.output)
