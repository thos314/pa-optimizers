# Extraction and Reproducibility Notes

## Source Selection

The retained training framework and PA modules come from the existing Qwen2.5
experiment code snapshot. Unlike the older `pa_release` draft, that snapshot
contains the standard `position_energy_lf_raw` map, the shared functional PA
transform, an independent PA-Muon optimizer, GQA-aware RoPE layouts, token-weighted
training metrics, and distributed optimizer checkpoint handling.

The LLaMA JSON configurations come from `pa_adam-main`. Their content, including
legacy configuration fields, is unchanged. Model configuration files select
`optimizer_type=standard`; this selects the dense model path.

## Preservation Policy

`source_manifest.json` records the SHA256 of every extracted file at its actual
source and release paths. All optimizer, frequency-profile, RoPE, model, dataset,
scheduler, checkpoint-helper, and Qwen entry modules are copied without internal
rewrites. Some of these complete modules contain dormant historical PA ablations
or model helpers. They are intentionally retained rather than edited out of a
shared implementation. They are not selected by the example launchers.

Only three copied files have extraction changes:

- `torchrun_main_DDP.py`: remove whole unrelated pullback/master-weight hooks
  and the optional weight-spectrum monitoring class/call sites.
- `mem_eff_pt/utils/args.py`: remove the corresponding switches and unused
  unrelated experiment switches; restrict the optimizer CLI to four methods and
  the distributed CLI to the implemented DDP path.
- `mem_eff_pt/utils/train_utils.py`: remove entire Adam/PA-Adam/SGD dispatch
  branches, retaining the four released optimizer branches unchanged.

`extraction.patch` records the exact differences. The trainer is not reformatted
or reconstructed. The new launchers and tests are release-only additions.
Original experiment directories and the older release draft are not modified.

## Scope

Included: AdamW, PA-AdamW, local Muon, PA-Muon, dense LLaMA configurations, Qwen2.5
entry/configuration, C4 manifest tools, DDP, gradient accumulation, evaluation,
checkpointing, local metrics, and optional W&B PA diagnostics.

Excluded: other optimizer projects, pullback/recovery, FP32 master-weight
wrappers, unrelated ablation launchers, cluster job queues, GPU reservation
programs, checkpoints, data caches, and experiment tracking archives. Ordinary
float32 arithmetic and RoPE precision handling remain part of the retained
algorithm; they are not master-weight training.

This is the original DDP framework, not the separate Nanotron integration. It
does not add tensor parallelism, FSDP, or DeepSpeed ZeRO. PA-Muon distributes
matrix-update ownership and its optimizer state within its existing algorithm;
that is not a claim of general-purpose ZeRO support.

## Reproduction Boundaries

The launchers contain explicit examples based on available experiment settings,
not a certified reconstruction of every archived paper run. The current Qwen
snapshot was also used for later experiments; preserving it exactly does not
prove it is the exact revision behind every plotted curve. Historical source
revision, tokenizer/data manifests, update precision, decay order, clipping,
Muon shape scaling, learning-rate schedule, and metrics must all be matched
before claiming numerical reproduction of a specific run.

In particular, standard PA is `position_energy_lf_raw`, with
`lambda_sq = 1 + kappa * theta**2`; it is not `rope_theta_raw`. The log variant
uses `log_clip`. These should not be silently interchanged.

The original non-matched Muon baseline and PA-Muon have distinct implementation
paths and may differ in rounding/state layout. Select `BASELINE_ENGINE=matched`
to use PA-Muon with `pa_apply_to=none` as an implementation-matched control.
Do not relabel this new control as a historical baseline run.

Use a fresh output directory for each launch. Full-state resume uses the direct
trainer CLI and the original checkpoint validation; changing GPU count for a
rank-sharded checkpoint is not promised. CPU optimizer state round trips are
not evidence of exact streaming-data continuation after arbitrary failures.

No GPU training, model download, or C4 download is performed as part of this
packaging task. Validation results are recorded separately in `VALIDATION.json`.

The two-rank CPU test uses two identical tiny LLaMA layers so the legacy local
Muon baseline's shape-sorted `all_gather` batches have equal tensor shapes.
The initial one-layer CPU probe failed at a mixed-shape batch because Gloo
does not accept that collective layout. The original optimizer is not patched
to work around this backend restriction. This test does not validate NCCL.
