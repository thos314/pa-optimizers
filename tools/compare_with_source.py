#!/usr/bin/env python3
"""Compare five-step CPU trajectories against the retained experiment source."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "docs/source_manifest.json").read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", default=manifest["source_roots"]["experiment_snapshot"])
    parser.add_argument("--report")
    args = parser.parse_args()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
               WANDB_MODE="disabled", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", GLOO_SOCKET_IFNAME="lo")
    with tempfile.TemporaryDirectory() as directory:
        for label, project in (("original", args.source_root), ("release", root)):
            with open(Path(directory) / f"{label}.log", "w") as log:
                result = subprocess.run([sys.executable, str(root / "tests/optimizer_probe.py"),
                                         "--project-root", str(project), "--output", f"{directory}/{label}.pt"],
                                        env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                print((Path(directory) / f"{label}.log").read_text(), file=sys.stderr)
                raise SystemExit(f"{label} probe failed")
        original = torch.load(f"{directory}/original.pt", weights_only=True)
        release = torch.load(f"{directory}/release.pt", weights_only=True)
        assert original.keys() == release.keys()
        tensors = 0
        for case in original:
            assert len(original[case]) == len(release[case]) == 5
            for a, b in zip(original[case], release[case]):
                assert a.keys() == b.keys()
                for name in a:
                    if not torch.equal(a[name], b[name]):
                        raise AssertionError(f"Numerical difference: {case}/{name}")
                    tensors += 1
    report = {"cases": sorted(original), "steps_per_case": 5, "compared_parameter_tensors": tensors,
              "all_parameters_bitwise_equal": True}
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
