"""CPU integration, geometry, checkpoint, and launcher checks."""

import copy
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

os.environ.setdefault("WANDB_MODE", "disabled")

import torch
import torch.distributed as dist
from transformers import Qwen2Config, Qwen2ForCausalLM

from mem_eff_pt.pt_scale import apply_pa_transform, build_position_aware_param_groups
from mem_eff_pt.pt_scale.pa_frequency_profile import get_pa_frequency_profile
from mem_eff_pt.utils.args import parse_args
from mem_eff_pt.utils.train_utils import build_optimizer
from tests.optimizer_probe import options, tiny_model

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.store = tempfile.TemporaryDirectory()
        dist.init_process_group("gloo", init_method=f"file://{cls.store.name}/store", rank=0, world_size=1)

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group()
        cls.store.cleanup()

    def test_retained_file_hashes(self):
        subprocess.run([os.sys.executable, "tools/verify_extraction.py"], cwd=ROOT, check=True)

    def test_four_optimizers_complete_forward_backward(self):
        for method in ("adamw", "pa_adamw", "muon", "pa_muon"):
            with self.subTest(method=method):
                torch.manual_seed(42)
                model = tiny_model()
                optimizer = build_optimizer(model, list(model.parameters()), options(parse_args, method))
                tokens = torch.randint(3, 64, (2, 8))
                before = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
                for _ in range(2):
                    loss = model(input_ids=tokens, labels=tokens).loss
                    self.assertTrue(torch.isfinite(loss).item())
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                self.assertFalse(torch.equal(before, model.model.layers[0].self_attn.q_proj.weight))
                self.assertTrue(all(torch.isfinite(p).all().item() for p in model.parameters()))

    def test_pa_state_roundtrip(self):
        for method in ("pa_adamw", "pa_muon"):
            with self.subTest(method=method):
                torch.manual_seed(42)
                model = tiny_model()
                optimizer = build_optimizer(model, list(model.parameters()), options(parse_args, method))
                for parameter in model.parameters():
                    parameter.grad = torch.randn_like(parameter)
                optimizer.step()
                resumed = copy.deepcopy(model)
                resumed_optimizer = build_optimizer(resumed, list(resumed.parameters()), options(parse_args, method))
                resumed_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
                for current, restored in zip(model.parameters(), resumed.parameters()):
                    current.grad = torch.randn_like(current)
                    restored.grad = current.grad.clone()
                optimizer.step()
                resumed_optimizer.step()
                for current, restored in zip(model.parameters(), resumed.parameters()):
                    torch.testing.assert_close(current, restored, rtol=0, atol=0)

    def test_raw_theta_profile(self):
        profile = get_pa_frequency_profile("position_energy_lf_raw", head_dim=64, rope_base=10000.0,
                                           max_length=256, position_kappa=35)
        expected = [1 + 35 * (10000 ** (-2 * i / 64)) ** 2 for i in range(32)]
        for actual, reference in zip(profile.lambda_sq, expected):
            self.assertAlmostEqual(actual, reference, places=12)

    def test_rotate_half_transform_uses_pairwise_not_row_inner_product(self):
        model = tiny_model()
        group = next(g for g in build_position_aware_param_groups(
            model, lambda_map="position_energy_lf_raw", position_kappa=35,
            theta_clip=0, scale_clip=0, radius_eps=1e-8,
        ) if g.get("position_aware"))
        parameter = group["params"][0].detach()
        direction = torch.randn_like(parameter)
        heads, dimension = group["num_heads"], group["head_dim"]
        data = parameter.float().reshape(heads, dimension, -1)
        update = direction.float().reshape_as(data)
        x, y = data[:, :dimension // 2], data[:, dimension // 2:]
        gx, gy = update[:, :dimension // 2], update[:, dimension // 2:]
        theta = 10000.0 ** (-2 * torch.arange(dimension // 2, dtype=torch.float32) / dimension)
        lambda_sq = (1 + 35 * theta.square()).view(1, -1, 1)
        radius = (x.square() + y.square()).clamp_min(1e-8)
        rho = 0.001 * (x * gx + y * gy) / radius
        phi = 0.001 * (y * gx - x * gy) / (lambda_sq * radius)
        expected = torch.cat(((1 - rho) * (x * phi.cos() - y * phi.sin()),
                              (1 - rho) * (x * phi.sin() + y * phi.cos())), dim=1).reshape_as(parameter)
        transformed = apply_pa_transform(parameter, direction, 0.001, group, {})
        torch.testing.assert_close(parameter.float() - 0.001 * transformed, expected, atol=2e-7, rtol=2e-6)

    def test_qwen_gqa_partition(self):
        config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                             tie_word_embeddings=True, rope_theta=10000.0)
        model = Qwen2ForCausalLM(config)
        for method in ("pa_adamw", "pa_muon"):
            with self.subTest(method=method):
                optimizer = build_optimizer(model, list(model.parameters()), options(parse_args, method))
                ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertEqual(set(ids), {id(p) for p in model.parameters()})
                aware = [g for g in optimizer.param_groups if g.get("position_aware")]
                self.assertEqual(sorted(g["num_heads"] for g in aware), [2, 4])

    def test_removed_flags_are_not_exposed(self):
        import contextlib
        import io
        for flag in ("--fp32_master", "--pullback", "--tag"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["--model_config", "configs/llama_130m.json", "--batch_size", "2", flag])

    def test_launcher_matrix_matches_parser(self):
        for size in ("130m", "350m", "1b", "qwen25_0p5b"):
            for method in ("adamw", "pa_adamw", "muon", "pa_muon"):
                with self.subTest(size=size, method=method):
                    env = dict(os.environ, DRY_RUN="1", DATA_MODE="synthetic", MODEL_SIZE=size,
                               OPTIMIZER=method, PYTHON_BIN=os.sys.executable)
                    result = subprocess.run(["bash", "scripts/train.sh"], cwd=ROOT, env=env,
                                            check=True, capture_output=True, text=True)
                    command = shlex.split(result.stdout.splitlines()[-1])
                    entry = next(i for i, word in enumerate(command) if word.endswith(".py"))
                    args = parse_args(command[entry + 1:])
                    self.assertEqual(args.total_batch_size, 256)
                    self.assertEqual(args.max_length, 256)
                    self.assertEqual(args.batch_size * args.gradient_accumulation * int(command[command.index("--nproc_per_node") + 1]), 256)


if __name__ == "__main__":
    unittest.main()
