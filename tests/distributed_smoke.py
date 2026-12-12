"""Two-rank CPU check of the unchanged matrix-update ownership paths."""

import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist

from mem_eff_pt.utils.args import parse_args
from mem_eff_pt.utils.train_utils import build_optimizer
from tests.optimizer_probe import options, tiny_model


def assert_synchronized(model):
    for parameter in model.parameters():
        replicas = [torch.empty_like(parameter) for _ in range(dist.get_world_size())]
        dist.all_gather(replicas, parameter.detach())
        for replica in replicas[1:]:
            torch.testing.assert_close(replica, replicas[0], rtol=0, atol=0)


def main():
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        for method in ("muon", "pa_muon"):
            torch.manual_seed(42)
            # Gloo requires equal-shaped all_gather inputs. Two identical
            # layers keep local Muon's shape-sorted ownership batches even.
            model = tiny_model(num_hidden_layers=2)
            optimizer = build_optimizer(model, list(model.parameters()), options(parse_args, method))
            for _ in range(3):
                # Identical gradients model DDP's synchronized gradient input.
                for parameter in model.parameters():
                    parameter.grad = torch.randn_like(parameter)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                assert_synchronized(model)
            restored_model = copy.deepcopy(model)
            restored_optimizer = build_optimizer(restored_model, list(restored_model.parameters()), options(parse_args, method))
            restored_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
            for current, restored in zip(model.parameters(), restored_model.parameters()):
                current.grad = torch.randn_like(current)
                restored.grad = current.grad.clone()
            optimizer.step()
            restored_optimizer.step()
            for current, restored in zip(model.parameters(), restored_model.parameters()):
                torch.testing.assert_close(current, restored, rtol=0, atol=0)
            assert_synchronized(restored_model)
        if dist.get_rank() == 0:
            print("DISTRIBUTED_CPU_CHECK " + json.dumps({"world_size": dist.get_world_size(),
                  "optimizers": ["muon", "pa_muon"], "synchronized_steps": 4,
                  "rank_local_state_roundtrip": True, "all_parameters_bitwise_equal": True}))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
