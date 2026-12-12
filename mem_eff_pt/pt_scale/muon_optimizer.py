import os

import torch
import torch.distributed as dist


_NS_COMPUTE_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _resolve_ns_compute_dtype(value: str | torch.dtype) -> tuple[str, torch.dtype]:
    if isinstance(value, torch.dtype):
        for name, dtype in _NS_COMPUTE_DTYPES.items():
            if value == dtype:
                return name, dtype
        raise ValueError(
            "Muon Newton--Schulz compute dtype must be torch.bfloat16 or "
            f"torch.float32, got {value}."
        )
    name = str(value).strip().lower()
    if name not in _NS_COMPUTE_DTYPES:
        raise ValueError(
            "MUON_NS_COMPUTE_DTYPE must be 'bfloat16' or 'float32', "
            f"got {value!r}."
        )
    return name, _NS_COMPUTE_DTYPES[name]


def zeropower_via_newtonschulz5(
    G,
    steps: int,
    compute_dtype: str | torch.dtype = "bfloat16",
):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    """
    assert G.ndim >= 2 # batched Muon implementation by @scottjmaddox, and put into practice in the record by @YouJiacheng
    a, b, c = (3.4445, -4.7750,  2.0315)
    _, resolved_compute_dtype = _resolve_ns_compute_dtype(compute_dtype)
    X = G.to(dtype=resolved_compute_dtype)
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A # quintic computation strategy adapted from suggestion by @jxbz, @leloykun, and @YouJiacheng
        X = a * X + B @ X
    
    if G.size(-2) > G.size(-1):
        X = X.mT
    # Preserve the local Muon implementation's historical output contract:
    # Newton--Schulz always returned BF16, even when its input was FP32.  The
    # new option changes only the internal recurrence precision.
    return X.to(dtype=torch.bfloat16)


def muon_update(
    grad,
    momentum,
    beta=0.95,
    ns_steps=5,
    nesterov=True,
    ns_compute_dtype: str | torch.dtype = "bfloat16",
):
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    if update.ndim == 4: # for the case of conv filters
        update = update.view(len(update), -1)
    update = zeropower_via_newtonschulz5(
        update,
        steps=ns_steps,
        compute_dtype=ns_compute_dtype,
    )
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update


def adam_update(grad, buf1, buf2, step, betas, eps):
    buf1.lerp_(grad, 1 - betas[0])
    buf2.lerp_(grad.square(), 1 - betas[1])
    buf1c = buf1 / (1 - betas[0]**step)
    buf2c = buf2 / (1 - betas[1]**step)
    return buf1c / (buf2c.sqrt() + eps)


class MuonWithAuxAdam_V1(torch.optim.Optimizer):
    """
    Distributed Muon variant that can be used for all parameters in the network, since it runs an
    internal AdamW for the parameters that are not compatible with Muon. The user must manually
    specify which parameters shall be optimized with Muon and which with Adam by passing in a
    list of param_groups with the `use_muon` flag set.

    The point of this class is to allow the user to have a single optimizer in their code, rather
    than having both a Muon and an Adam which each need to be stepped.

    You can see an example usage below:

    https://github.com/KellerJordan/modded-nanogpt/blob/master/records/052525_MuonWithAuxAdamExample/b01550f9-03d8-4a9c-86fe-4ab434f1c5e0.txt#L470
    ```
    hidden_matrix_params = [p for n, p in model.blocks.named_parameters() if p.ndim >= 2 and "embed" not in n]
    embed_params = [p for n, p in model.named_parameters() if "embed" in n]
    scalar_params = [p for p in model.parameters() if p.ndim < 2]
    head_params = [model.lm_head.weight]

    from muon import MuonWithAuxAdam
    adam_groups = [dict(params=head_params, lr=0.22), dict(params=embed_params, lr=0.6), dict(params=scalar_params, lr=0.04)]
    adam_groups = [dict(**g, betas=(0.8, 0.95), eps=1e-8, use_muon=False) for g in adam_groups]
    muon_group = dict(params=hidden_matrix_params, lr=0.05, momentum=0.95, use_muon=True)
    param_groups = [*adam_groups, muon_group]
    optimizer = MuonWithAuxAdam(param_groups)
    ```
    """
    def __init__(self, param_groups):
        default_ns_compute_dtype, _ = _resolve_ns_compute_dtype(
            os.environ.get("MUON_NS_COMPUTE_DTYPE", "bfloat16")
        )
        muon_ns_compute_dtypes = set()
        for group in param_groups:
            assert "use_muon" in group
            if group["use_muon"]:
                group["params"] = sorted(group["params"], key=lambda x: x.size(), reverse=True)
                # defaults
                group["lr"] = group.get("lr", 0.02)
                group["momentum"] = group.get("momentum", 0.95)
                group["weight_decay"] = group.get("weight_decay", 0)
                ns_compute_dtype, _ = _resolve_ns_compute_dtype(
                    group.get("ns_compute_dtype", default_ns_compute_dtype)
                )
                group["ns_compute_dtype"] = ns_compute_dtype
                muon_ns_compute_dtypes.add(ns_compute_dtype)
                assert set(group.keys()) == set([
                    "params",
                    "lr",
                    "momentum",
                    "weight_decay",
                    "use_muon",
                    "ns_compute_dtype",
                ])
            else:
                # defaults
                group["lr"] = group.get("lr", 3e-4)
                group["betas"] = group.get("betas", (0.9, 0.95))
                group["eps"] = group.get("eps", 1e-8)
                group["weight_decay"] = group.get("weight_decay", 0)
                assert set(group.keys()) == set(["params", "lr", "betas", "eps", "weight_decay", "use_muon"])
        if len(muon_ns_compute_dtypes) > 1:
            raise ValueError(
                "Local Muon parameter groups have inconsistent Newton--Schulz "
                f"compute dtypes: {sorted(muon_ns_compute_dtypes)}"
            )
        self.ns_compute_dtype_name = next(
            iter(muon_ns_compute_dtypes), default_ns_compute_dtype
        )
        super().__init__(param_groups, dict())

    def load_state_dict(self, state_dict):
        checkpoint_groups = state_dict.get("param_groups", [])
        checkpoint_ns_compute_dtypes = set()
        for group in checkpoint_groups:
            if group.get("use_muon", False):
                ns_compute_dtype, _ = _resolve_ns_compute_dtype(
                    group.get("ns_compute_dtype", "bfloat16")
                )
                checkpoint_ns_compute_dtypes.add(ns_compute_dtype)
        if len(checkpoint_ns_compute_dtypes) > 1:
            raise ValueError(
                "Restored local Muon parameter groups have inconsistent "
                "Newton--Schulz compute dtypes: "
                f"{sorted(checkpoint_ns_compute_dtypes)}"
            )

        requested_ns_compute_dtype = self.ns_compute_dtype_name
        super().load_state_dict(state_dict)
        restored_ns_compute_dtypes = set()
        for group in self.param_groups:
            if group.get("use_muon", False):
                ns_compute_dtype, _ = _resolve_ns_compute_dtype(
                    group.get("ns_compute_dtype", "bfloat16")
                )
                group["ns_compute_dtype"] = ns_compute_dtype
                restored_ns_compute_dtypes.add(ns_compute_dtype)
        if len(restored_ns_compute_dtypes) > 1:
            raise ValueError(
                "Restored local Muon parameter groups have inconsistent "
                "Newton--Schulz compute dtypes: "
                f"{sorted(restored_ns_compute_dtypes)}"
            )
        restored_ns_compute_dtype = next(
            iter(restored_ns_compute_dtypes), "bfloat16"
        )
        self.ns_compute_dtype_name = restored_ns_compute_dtype
        if (
            restored_ns_compute_dtype != requested_ns_compute_dtype
            and (
                not dist.is_available()
                or not dist.is_initialized()
                or dist.get_rank() == 0
            )
        ):
            print(
                "MUON_NS_COMPUTE_DTYPE_RESTORED "
                f"requested={requested_ns_compute_dtype} "
                f"checkpoint={restored_ns_compute_dtype}",
                flush=True,
            )

    def distributed_state_dict_is_sharded(self):
        """Muon matrix momentum exists only on its deterministic owner rank."""

        return (
            dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        )

    @torch.no_grad()
    def step(self, closure=None):

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                params = group["params"]
                if not params:
                    continue

                distributed = dist.is_available() and dist.is_initialized()
                world_size = dist.get_world_size() if distributed else 1
                rank = dist.get_rank() if distributed else 0
                padding = (-len(params)) % world_size
                params_pad = params + [torch.empty_like(params[-1])] * padding

                for base_i in range(0, len(params), world_size):
                    if base_i + rank < len(params):
                        p = params[base_i + rank]
                        if p.grad is None:
                            # continue
                            p.grad = torch.zeros_like(p)  # Force synchronization
                        state = self.state[p]
                        if len(state) == 0:
                            state["momentum_buffer"] = torch.zeros_like(p)
                        update = muon_update(
                            p.grad,
                            state["momentum_buffer"],
                            beta=group["momentum"],
                            ns_compute_dtype=group.get(
                                "ns_compute_dtype", "bfloat16"
                            ),
                        )
                        p.mul_(1 - group["lr"] * group["weight_decay"])
                        p.add_(update.reshape(p.shape), alpha=-group["lr"])
                    if distributed:
                        dist.all_gather(
                            params_pad[base_i:base_i + world_size],
                            params_pad[base_i + rank],
                        )
            else:
                for p in group["params"]:
                    if p.grad is None:
                        # continue
                        p.grad = torch.zeros_like(p)  # Force synchronization
                    state = self.state[p]
                    if len(state) == 0:
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                        state["step"] = 0
                    state["step"] += 1
                    update = adam_update(p.grad, state["exp_avg"], state["exp_avg_sq"],
                                         state["step"], group["betas"], group["eps"])
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])

        return loss
