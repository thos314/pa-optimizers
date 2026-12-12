# Position-Aware Optimizers for RoPE Models

PA modifies an optimizer's update to respect the paired geometry of rotary
position embeddings (RoPE). This repository contains **PA-AdamW** and **PA-Muon**,
their AdamW/Muon controls, and the original DDP pretraining framework used in
our experiments. The retained optimizer modules are copied unchanged from the
experiment source, rather than reimplemented for this release.

This is a release candidate for author review. Source preservation checks do
not certify that every example command reproduces an archived paper curve.
See [extraction and reproduction notes](docs/EXTRACTION.md) for the exact scope.

## Method

Let a RoPE head have dimension $d$ and base $b$. Its inverse frequencies are

$$
\theta_i=b^{-2i/d},\qquad i=0,\ldots,d/2-1.
$$

For the LLaMA/Qwen `rotate_half` convention, PA pairs output coordinates
$(i,i+d/2)$ **within each head** of the query/key projection. For a fixed input
column, write a parameter pair as $(x,y)$ and the base optimizer's descent
direction as $(u_x,u_y)$. The default `scale_rotate` update is

$$
r^2=\max(x^2+y^2,\varepsilon),\qquad
\rho=\eta\frac{xu_x+yu_y}{r^2},\qquad
\phi=\eta\frac{yu_x-xu_y}{\lambda_i^2r^2},
$$

$$
\begin{pmatrix}x'\\y'\end{pmatrix}
=(1-\rho)
\begin{pmatrix}\cos\phi&-\sin\phi\\\sin\phi&\cos\phi\end{pmatrix}
\begin{pmatrix}x\\y\end{pmatrix}.
$$

These operations are **elementwise over paired entries**, not inner products
over an entire weight row. The standard position-energy mapping is

$$
\lambda_i^2=1+\kappa\theta_i^2.
$$

It uses `--pa_lambda_map position_energy_lf_raw`. The historical log variant
uses `log_clip`, whose implementation constructs a clipped log-frequency
multiplier and then squares it. The two maps are separate choices.

PA-AdamW supplies the bias-corrected Adam direction. PA-Muon supplies the Muon
direction **after** momentum, Newton-Schulz iteration, and shape adjustment.
Only Q/K weights receive PA; other parameters keep their underlying optimizer.
Embeddings, normalization parameters and output heads use the AdamW fallback
in PA-Muon. Q and K head counts are resolved separately for GQA models.

Optional radial/angle clips apply to $\rho$ and $\phi$ before retraction.
`pa_then_decay` computes the effective PA direction at the pre-decay parameter,
then applies decoupled weight decay and that direction. `decay_then_pa`
computes the PA retraction at the decayed parameter. The examples specify the
order explicitly rather than relying on historical defaults.

## Requirements

- Linux, Python 3.10, PyTorch 2.8.0, Transformers 4.55.4.
- CUDA-capable GPUs for training; the test suite can run on CPU.
- C4/en and the corresponding tokenizer, either streamed or prepared locally.

`requirements.txt` pins the packages observed in the local LW-OPT environment.
Install the PyTorch build appropriate for your accelerator/driver first, then:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

Alternatively, create the supplied environment:

```bash
conda env create -f environment.yml
conda activate pa-optimizers
```

A clean installation on a different machine has not been validated. No external
`muon` package is required by the example scripts: they explicitly select the
bundled implementation.

## Quick Start

Run from this repository's root. The four scripts launch one experiment each;
they do not reserve GPUs, kill other jobs, or create background queues.

```bash
# Inspect a command without allocating GPUs, downloading data, or writing outputs.
DRY_RUN=1 bash scripts/train_pa_adamw.sh

# LLaMA-130M examples: choose a fresh output directory for each run.
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train_adamw.sh
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train_pa_adamw.sh
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train_muon.sh
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train_pa_muon.sh

# LLaMA-350M: four GPUs, 60k updates by default.
CUDA_VISIBLE_DEVICES=0,1,2,3 MODEL_SIZE=350m bash scripts/train_pa_muon.sh

# PA log variant. Save separately from the standard PA run.
PA_LAMBDA_MAP=log_clip OUTPUT_DIR=outputs/130m_pa_adamw_log \
    bash scripts/train_pa_adamw.sh
```

The four 130M commands above use example tuned rates; they are not a controlled
same-learning-rate experiment. Override `LR`, `ADAM_LR`, and `QK_LR` explicitly
when holding the learning rates fixed.

```bash
# Implementation-matched Muon control: same PA-Muon engine, PA disabled.
BASELINE_ENGINE=matched LR=0.012 ADAM_LR=0.0024 \
    OUTPUT_DIR=outputs/130m_muon_matched bash scripts/train_muon.sh
LR=0.012 ADAM_LR=0.0024 OUTPUT_DIR=outputs/130m_pa_muon_same_lr \
    bash scripts/train_pa_muon.sh
```

For a disposable capacity/smoke check, `DATA_MODE=synthetic TRAIN_STEPS=5
WARMUP_STEPS=1` selects random token batches without downloading C4/tokenizers.
It still runs a model on GPUs and is not an accuracy experiment.

### Settings

| Variable | Meaning / example default |
| --- | --- |
| `MODEL_SIZE` | `130m`, `350m`, `1b`, or `qwen25_0p5b` |
| `NPROC_PER_NODE` | GPU count; 2 for 130M, 4 otherwise |
| `MICRO_BATCH_SIZE` | Sequences per GPU per microstep; 16 |
| `GLOBAL_BATCH_SIZE` | Sequences per optimizer update across GPUs; 256 |
| `MAX_LENGTH` | Sequence length; 256 |
| `TRAIN_STEPS` | Optimizer updates; 20k / 60k / 10k / 80k respectively |
| `WARMUP_STEPS` | Linear warmup; 10% of the update budget |
| `LR`, `ADAM_LR`, `QK_LR` | Main/matrix, auxiliary AdamW, and PA-Muon Q/K rates |
| `WEIGHT_DECAY` | Decoupled weight decay; 0.1 |
| `GRAD_CLIPPING` | Global gradient-norm clip threshold; 1.0 |
| `PA_POSITION_KAPPA` | Standard PA strength; 35 / 70 / 35 / 15 respectively |
| `PA_LAMBDA_MAP` | `position_energy_lf_raw` or `log_clip` |
| `PA_LAMBDA_MIN`, `PA_LAMBDA_MAX` | Log-map multiplier bounds; 1.0 and 4.0; not a clamp on the raw position-energy map |
| `PA_SCALE_CLIP`, `PA_THETA_CLIP` | Radial/angle step clips; 0 disables each in the examples |
| `PA_RADIUS_EPS` | Floor on squared pair radius; 1e-8 |
| `PA_ADAMW_DECAY_ORDER`, `PA_MUON_DECAY_ORDER` | Examples use `pa_then_decay` |
| `NS_COMPUTE_DTYPE` | Muon Newton-Schulz compute dtype; `bfloat16` |
| `EVAL_EVERY`, `SAVE_EVERY` | Validation / checkpoint intervals; 500 / 2000 |
| `ACTIVATION_CHECKPOINTING` | 1 enables model activation checkpointing |
| `OUTPUT_DIR` | Fresh output directory; defaults under `outputs/` |
| `WANDB_MODE` | `disabled` by default; `offline` or `online` also supported |

The scripts set Adam betas to $(0.9,0.95)$, Muon momentum to $0.95$, five
Newton-Schulz iterations, original Muon shape scaling, and cosine decay to zero.
All learning rates above are peak rates before scheduling. Extra trainer CLI
arguments can be appended to a script.

$$
B_{\mathrm{global}}=B_{\mathrm{micro}}\times N_{\mathrm{GPU}}\times A,
\qquad T_{\mathrm{nominal}}=B_{\mathrm{global}}\times L\times S.
$$

The launcher computes accumulation $A$ and rejects a nonintegral batch layout.
Actual supervised-token counts exclude padding and causal-shift omissions.
GPU memory capacity must be checked on the target device; the 1B example is a
configuration template, not a guarantee of fitting an arbitrary four-GPU host.

## Data and Tokenizers

LLaMA examples default to the original pinned `t5-base` tokenizer and C4/en
streaming. The scripts use the official Hugging Face endpoint by default;
`HF_ENDPOINT` can select an explicit alternate endpoint. For local data, the
preserved loader requires both the data root and its ordered snapshot manifest:

```bash
DATA_MODE=local DATASET_PATH=/path/to/c4 \
DATASET_MANIFEST=/path/to/c4_manifest.json \
    bash scripts/train_pa_adamw.sh
```

`scripts/c4_snapshot.py` exports, downloads, and verifies immutable data/tokenizer
manifests. Preparing a full C4 snapshot can require substantial disk space; no
download is started automatically by this packaging step.

```bash
python scripts/c4_snapshot.py --help
python scripts/c4_snapshot.py export-c4-manifest --help
python scripts/c4_snapshot.py export-tokenizer-manifest --help
```

For Qwen2.5-0.5B, use its preserved architecture/tokenizer preflight and local C4:

```bash
MODEL_SIZE=qwen25_0p5b DATA_MODE=local \
DATASET_PATH=/path/to/c4 DATASET_MANIFEST=/path/to/c4_manifest.json \
TOKENIZER_PATH=/path/to/qwen-tokenizer TOKENIZER_MANIFEST=/path/to/tokenizer_manifest.json \
    bash scripts/train_pa_muon.sh
```

The Qwen launcher uses implementation-matched PA engines for baseline roles
with `pa_apply_to=none`. It preserves GQA layout checks, tied embeddings, and
float32 RoPE-frequency handling during BF16 model conversion. This is not
FP32-master-weight training. Dataset/tokenizer revisions and manifest formats
remain those enforced by the original loader and Qwen preflight.

## Metrics and Checkpoints

The preserved trainer writes `run_config.json` and `training_metrics.jsonl` to
the output directory, and saves model, optimizer, scheduler and training-state
checkpoints. Training metrics use token-weighted update loss. PA profile
metadata and sampled PA/Muon diagnostics are retained. The historical
`grad_norm` metric is a sum of per-parameter norms recorded after clipping,
not the global pre-clipping norm.

Enable W&B only after authenticating separately:

```bash
wandb login
WANDB_MODE=online WANDB_PROJECT_NAME=pa-optimizers bash scripts/train_pa_muon.sh
```

The new launcher refuses an existing output directory. To resume, use the
original entry point directly with `--continue_from` and the original run's
other settings. Rank-sharded optimizer checkpoints require the original
compatible world size; exact continuation with a changed topology is not
promised.

## Code Map

```text
torchrun_main_DDP.py                 Original shared DDP trainer
mem_eff_pt/
  pt_scale/
    my_adam_optimizer.py            PA-AdamW and shared PA transform
    pa_muon_optimizer.py            PA-Muon, partitioning, distributed state
    muon_optimizer.py               Local Muon baseline
    pa_frequency_profile.py         Standard/log maps and PA profile metadata
    rope_layout.py                  Per-model Q/K head layout, including GQA
  eff_pretraining/                  Original LLaMA, C4, schedulers, data loaders
  utils/                           CLI and model/optimizer construction
configs/                           Original LLaMA JSON definitions
experiments/qwen25/                 Preserved Qwen preflight and config
scripts/                           Portable launchers and C4 manifest utility
tests/                             CPU integration and numerical probes
tools/verify_extraction.py          Source hash audit
docs/                              Extraction diff, provenance, validation
```

This package supports the existing **DDP** training path, not Nanotron, tensor
parallelism, or general-purpose ZeRO. PA-Muon retains its own distributed
matrix-state ownership logic. Independent FP32 master-weight and pullback
experiments are not included.

## Validation and Release Status

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' WANDB_MODE=disabled \
    OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo \
    python -m unittest tests.test_release -v
python tools/verify_extraction.py
```

The optional distributed CPU check uses two ranks and a two-layer tiny model:

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' WANDB_MODE=disabled \
    OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo \
    python -m torch.distributed.run --standalone --nproc_per_node 2 tests/distributed_smoke.py
```

The CPU tests require permission to open local loopback sockets for Gloo.
`docs/VALIDATION.json` records packaging checks, including source-versus-release
optimizer comparisons. CPU checks do not establish full GPU throughput, memory
capacity, or reproduction of the paper's final losses.

Before publishing, reconcile the exact historical recipes and upstream license
notices, then add the final paper citation and project license. See
[THIRD_PARTY.md](THIRD_PARTY.md). No checkpoints, datasets, credentials, or W&B
archives are distributed here.
