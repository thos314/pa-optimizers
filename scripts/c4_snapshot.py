#!/usr/bin/env python3
"""Export, download, verify, and fingerprint pinned C4/tokenizer snapshots."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import functools
import hashlib
import importlib.util
import json
import numbers
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence
from urllib.parse import quote


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
C4_DATA_PATH = PROJECT_ROOT / "mem_eff_pt" / "eff_pretraining" / "c4_data.py"
_C4_SPEC = importlib.util.spec_from_file_location("pa_c4_data_standalone", C4_DATA_PATH)
if _C4_SPEC is None or _C4_SPEC.loader is None:
    raise RuntimeError(f"Could not load C4 helper module from {C4_DATA_PATH}")
_C4_DATA = importlib.util.module_from_spec(_C4_SPEC)
_C4_SPEC.loader.exec_module(_C4_DATA)

C4_CONFIG_NAME = _C4_DATA.C4_CONFIG_NAME
C4_EXPECTED_SHARDS = _C4_DATA.C4_EXPECTED_SHARDS
C4_MANIFEST_SCHEMA_VERSION = _C4_DATA.C4_MANIFEST_SCHEMA_VERSION
C4_PINNED_REVISION = _C4_DATA.C4_PINNED_REVISION
C4_REPO_ID = _C4_DATA.C4_REPO_ID
T5_TOKENIZER_FILES = _C4_DATA.T5_TOKENIZER_FILES
T5_TOKENIZER_PINNED_REVISION = _C4_DATA.T5_TOKENIZER_PINNED_REVISION
T5_TOKENIZER_REPO_ID = _C4_DATA.T5_TOKENIZER_REPO_ID
QWEN3_TOKENIZER_FILES = _C4_DATA.QWEN3_TOKENIZER_FILES
QWEN3_TOKENIZER_PINNED_REVISION = _C4_DATA.QWEN3_TOKENIZER_PINNED_REVISION
QWEN3_TOKENIZER_REPO_ID = _C4_DATA.QWEN3_TOKENIZER_REPO_ID
TOKENIZER_FILES_BY_REPO = _C4_DATA.TOKENIZER_FILES_BY_REPO
load_c4_manifest = _C4_DATA.load_c4_manifest
load_local_c4_split = _C4_DATA.load_local_c4_split
manifest_entries_sha256 = _C4_DATA.manifest_entries_sha256
resolve_local_tokenizer_snapshot = _C4_DATA.resolve_local_tokenizer_snapshot
sha256_file = _C4_DATA.sha256_file
validate_c4_manifest = _C4_DATA.validate_c4_manifest
validate_tokenizer_manifest = _C4_DATA.validate_tokenizer_manifest


DEFAULT_ENDPOINT = "https://hf-mirror.com"
_PRINT_LOCK = threading.Lock()

FINGERPRINT_SAMPLE_COUNT = 256
FINGERPRINT_MAX_LENGTH = 256
FINGERPRINT_SHUFFLE_BUFFER_SIZE = 10_000
FINGERPRINT_FIELDS = ("raw_sha256", "text_sha256", "token_sha256")
FINGERPRINT_CASES = (
    {
        "name": "train_shuffled_seed42",
        "split": "train",
        "shuffled": True,
        "seed": 42,
    },
    {
        "name": "validation_shuffled_seed42",
        "split": "validation",
        "shuffled": True,
        "seed": 42,
    },
    {
        "name": "validation_shuffled_seed12345",
        "split": "validation",
        "shuffled": True,
        "seed": 12345,
    },
    {
        "name": "train_unshuffled",
        "split": "train",
        "shuffled": False,
        "seed": None,
    },
    {
        "name": "validation_unshuffled",
        "split": "validation",
        "shuffled": False,
        "seed": None,
    },
)
FINGERPRINT_GOLDEN_CASE = "train_shuffled_seed42"
FINGERPRINT_GOLDEN = {
    "raw_sha256": "13444adb9abec3be950b3bf0d4d70b02ba435b03a6121a6b208a2be10fb2eda7",
    "text_sha256": "dd821ee933df31b3fc74f478f8f08dcb018937dbf239a42ffabf3e812c3a3b78",
    "token_sha256": "96fb2395c881383689ea4ddeb0275c777e57808d82ccfb09cf34a3c9885d0c19",
}
FINGERPRINT_TOKEN_GOLDENS = {
    T5_TOKENIZER_REPO_ID: FINGERPRINT_GOLDEN["token_sha256"],
}
FINGERPRINT_OFFLINE_ENV = (
    "HF_HUB_OFFLINE",
    "HF_DATASETS_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, path)


def _print(message: str) -> None:
    with _PRINT_LOCK:
        print(message, flush=True)


def _require_full_revision(revision: str, label: str) -> None:
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError(
            f"{label} must be a full 40-character commit SHA, got {revision!r}."
        )


def _repo_path_from_builder_uri(uri: object, repo_id: str, revision: str) -> str:
    value = str(uri)
    prefix = f"hf://datasets/{repo_id}@{revision}/"
    if not value.startswith(prefix):
        raise ValueError(f"Unexpected C4 builder data URI: {value!r}")
    return value[len(prefix) :]


def export_c4_manifest(args: argparse.Namespace) -> int:
    _require_full_revision(args.revision, "C4 revision")

    # Configure the mirror before datasets/huggingface_hub are imported.  This
    # also rewrites absolute pagination URLs returned by some mirror versions.
    from hf_mirror_patch import configure_hf_mirror

    configure_hf_mirror(args.endpoint, verbose=False)
    import datasets
    import huggingface_hub
    from huggingface_hub import HfApi

    builder = datasets.load_dataset_builder(
        C4_REPO_ID,
        C4_CONFIG_NAME,
        revision=args.revision,
    )
    ordered_paths: Dict[str, List[str]] = {}
    for split in C4_EXPECTED_SHARDS:
        ordered_paths[split] = [
            _repo_path_from_builder_uri(uri, C4_REPO_ID, args.revision)
            for uri in builder.config.data_files[split]
        ]

    info = HfApi(endpoint=args.endpoint).dataset_info(
        C4_REPO_ID,
        revision=args.revision,
        files_metadata=True,
    )
    if info.sha != args.revision:
        raise RuntimeError(
            f"Hub resolved C4 revision to {info.sha}, expected {args.revision}."
        )
    siblings = {sibling.rfilename: sibling for sibling in info.siblings}

    files: List[Dict[str, Any]] = []
    global_order = 0
    for split, expected_count in C4_EXPECTED_SHARDS.items():
        paths = ordered_paths[split]
        if len(paths) != expected_count:
            raise RuntimeError(
                f"datasets builder exposed {len(paths)} C4 {split} shards; "
                f"expected {expected_count}."
            )
        denominator = f"{expected_count:05d}"
        pattern = re.compile(
            rf"^en/c4-{re.escape(split)}\.(\d{{5}})-of-{denominator}\.json\.gz$"
        )
        for shard_index, repo_path in enumerate(paths):
            match = pattern.fullmatch(repo_path)
            if match is None or int(match.group(1)) != shard_index:
                raise RuntimeError(
                    f"Unexpected ordered C4 {split} shard at index {shard_index}: "
                    f"{repo_path!r}."
                )
            sibling = siblings.get(repo_path)
            if sibling is None or sibling.size is None or sibling.lfs is None:
                raise RuntimeError(f"Missing Hub LFS metadata for {repo_path!r}.")
            if sibling.lfs.sha256 is None:
                raise RuntimeError(f"Missing Hub LFS SHA256 for {repo_path!r}.")
            files.append(
                {
                    "blob_id": sibling.blob_id,
                    "order": global_order,
                    "path": repo_path,
                    "sha256": sibling.lfs.sha256,
                    "shard_count": expected_count,
                    "shard_index": shard_index,
                    "size": int(sibling.size),
                    "split": split,
                }
            )
            global_order += 1

    payload: Dict[str, Any] = {
        "schema_version": C4_MANIFEST_SCHEMA_VERSION,
        "kind": "c4_ordered_snapshot",
        "repo_type": "dataset",
        "repo_id": C4_REPO_ID,
        "config_name": C4_CONFIG_NAME,
        "requested_revision": args.revision,
        "resolved_revision": info.sha,
        "hub_last_modified_utc": (
            info.last_modified.isoformat() if info.last_modified is not None else None
        ),
        "generated_at_utc": _utc_now(),
        "generator": {
            "datasets": datasets.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "script": str(Path(__file__).name),
        },
        "order_contract": (
            "datasets.load_dataset_builder(...).config.data_files order; "
            "train then validation; numeric shard indices validated contiguous"
        ),
        "expected_shards": dict(C4_EXPECTED_SHARDS),
        "total_bytes": sum(entry["size"] for entry in files),
        "files": files,
    }
    payload["ordered_entries_sha256"] = manifest_entries_sha256(payload)
    validate_c4_manifest(payload, expected_revision=args.revision)
    output = Path(args.output).expanduser().resolve()
    _atomic_json(output, payload)
    _print(f"C4_MANIFEST: PASS path={output}")
    _print(f"resolved_revision={info.sha}")
    _print(f"ordered_entries_sha256={payload['ordered_entries_sha256']}")
    _print(f"files={len(files)} total_bytes={payload['total_bytes']}")
    return 0


def export_tokenizer_manifest(args: argparse.Namespace) -> int:
    _require_full_revision(args.revision, "tokenizer revision")
    from huggingface_hub import HfApi

    info = HfApi(endpoint=args.endpoint).model_info(
        args.repo_id,
        revision=args.revision,
        files_metadata=True,
    )
    if info.sha != args.revision:
        raise RuntimeError(
            f"Hub resolved tokenizer revision to {info.sha}, expected {args.revision}."
        )
    siblings = {sibling.rfilename: sibling for sibling in info.siblings}
    requested_files = tuple(
        getattr(args, "file", None) or TOKENIZER_FILES_BY_REPO.get(args.repo_id, ())
    )
    if not requested_files:
        raise ValueError(
            f"No pinned tokenizer file contract is registered for {args.repo_id!r}; "
            "pass each required repo-relative path with --file."
        )
    if len(set(requested_files)) != len(requested_files):
        raise ValueError("Tokenizer --file entries must be unique.")
    files: List[Dict[str, Any]] = []
    for order, repo_path in enumerate(requested_files):
        sibling = siblings.get(repo_path)
        if sibling is None or sibling.size is None or sibling.blob_id is None:
            raise RuntimeError(f"Missing tokenizer metadata for {repo_path!r}.")
        entry: Dict[str, Any] = {
            "blob_id": sibling.blob_id,
            "order": order,
            "path": repo_path,
            "size": int(sibling.size),
            "split": "tokenizer",
        }
        if sibling.lfs is not None and sibling.lfs.sha256 is not None:
            entry["sha256"] = sibling.lfs.sha256
        files.append(entry)

    payload = {
        "schema_version": 1,
        "kind": "tokenizer_snapshot",
        "repo_type": "model",
        "repo_id": info.id,
        "requested_repo_id": args.repo_id,
        "requested_revision": args.revision,
        "resolved_revision": info.sha,
        "hub_last_modified_utc": (
            info.last_modified.isoformat() if info.last_modified is not None else None
        ),
        "generated_at_utc": _utc_now(),
        "total_bytes": sum(entry["size"] for entry in files),
        "files": files,
    }
    payload["ordered_entries_sha256"] = manifest_entries_sha256(payload)
    validate_tokenizer_manifest(
        payload,
        expected_repo_id=args.repo_id,
        expected_revision=args.revision,
    )
    output = Path(args.output).expanduser().resolve()
    _atomic_json(output, payload)
    _print(f"TOKENIZER_MANIFEST: PASS path={output}")
    _print(f"resolved_revision={info.sha}")
    _print(f"files={len(files)} total_bytes={payload['total_bytes']}")
    return 0


def _load_download_manifest(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("kind") == "c4_ordered_snapshot":
        return validate_c4_manifest(payload)
    if payload.get("kind") != "tokenizer_snapshot":
        raise ValueError(f"Unsupported snapshot manifest kind: {payload.get('kind')!r}")
    return validate_tokenizer_manifest(payload)


def _git_blob_sha1(path: Path, size: int) -> str:
    digest = hashlib.sha1()
    digest.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _entry_identity(entry: Mapping[str, Any]) -> str:
    return str(entry.get("sha256") or entry.get("blob_id") or "")


def _safe_destination(root: Path, relative_path: str) -> Path:
    destination = (root / relative_path).resolve()
    try:
        destination.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Snapshot path escapes destination root: {relative_path!r}") from exc
    return destination


def _marker_path(root: Path, entry: Mapping[str, Any]) -> Path:
    path_digest = hashlib.sha256(str(entry["path"]).encode("utf-8")).hexdigest()
    return root / ".snapshot_state" / "verified" / f"{path_digest}.json"


def _marker_matches(marker: Path, destination: Path, entry: Mapping[str, Any]) -> bool:
    try:
        with marker.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        stat = destination.stat()
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
        return False
    return (
        payload.get("path") == entry.get("path")
        and payload.get("identity") == _entry_identity(entry)
        and int(payload.get("size", -1)) == int(entry["size"])
        and int(payload.get("mtime_ns", -1)) == stat.st_mtime_ns
        and stat.st_size == int(entry["size"])
    )


def _verify_file(path: Path, entry: Mapping[str, Any]) -> None:
    expected_size = int(entry["size"])
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"size mismatch for {path}: actual={actual_size}, expected={expected_size}"
        )
    expected_sha256 = entry.get("sha256")
    if expected_sha256:
        actual_sha256 = sha256_file(path)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"SHA256 mismatch for {path}: actual={actual_sha256}, "
                f"expected={expected_sha256}"
            )
    else:
        expected_blob = entry.get("blob_id")
        actual_blob = _git_blob_sha1(path, expected_size)
        if actual_blob != expected_blob:
            raise ValueError(
                f"Git blob SHA1 mismatch for {path}: actual={actual_blob}, "
                f"expected={expected_blob}"
            )


def _write_marker(root: Path, destination: Path, entry: Mapping[str, Any]) -> None:
    stat = destination.stat()
    marker = _marker_path(root, entry)
    _atomic_json(
        marker,
        {
            "verified_at_utc": _utc_now(),
            "path": entry["path"],
            "identity": _entry_identity(entry),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
    )


def _resolve_url(endpoint: str, manifest: Mapping[str, Any], entry: Mapping[str, Any]) -> str:
    endpoint = endpoint.rstrip("/")
    repo_id = str(manifest["repo_id"])
    revision = str(manifest["resolved_revision"])
    repo_path = quote(str(entry["path"]), safe="/")
    if manifest["repo_type"] == "dataset":
        return f"{endpoint}/datasets/{repo_id}/resolve/{revision}/{repo_path}"
    return f"{endpoint}/{repo_id}/resolve/{revision}/{repo_path}"


def _selected_entries(
    manifest: Mapping[str, Any], splits: Sequence[str] | None
) -> List[Dict[str, Any]]:
    entries = [dict(entry) for entry in manifest["files"]]
    if not splits:
        return entries
    requested = set(splits)
    selected = [entry for entry in entries if entry.get("split") in requested]
    present = {str(entry.get("split")) for entry in selected}
    missing = requested - present
    if missing:
        raise ValueError(f"Manifest has no entries for requested splits: {sorted(missing)}")
    return selected


@functools.lru_cache(maxsize=1)
def _curl_supports_retry_all_errors() -> bool:
    """Return whether the installed curl accepts --retry-all-errors."""

    try:
        process = subprocess.Popen(
            ["curl", "--help", "all"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        help_text, _ = process.communicate(timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return process.returncode == 0 and "--retry-all-errors" in help_text


def _download_one(
    *,
    root: Path,
    endpoint: str,
    manifest: Mapping[str, Any],
    entry: Mapping[str, Any],
) -> str:
    destination = _safe_destination(root, str(entry["path"]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    marker = _marker_path(root, entry)
    if destination.is_file() and _marker_matches(marker, destination, entry):
        return "cached"
    if destination.exists():
        _verify_file(destination, entry)
        _write_marker(root, destination, entry)
        return "verified-existing"

    partial = destination.with_name(f"{destination.name}.part")
    expected_size = int(entry["size"])
    if partial.exists() and partial.stat().st_size > expected_size:
        raise ValueError(
            f"Partial file is larger than expected; inspect it manually: {partial}"
        )
    if partial.exists() and partial.stat().st_size == expected_size:
        _verify_file(partial, entry)
    else:
        url = _resolve_url(endpoint, manifest, entry)
        command = [
            "curl",
            "--location",
            "--fail",
            "--show-error",
            "--silent",
            "--continue-at",
            "-",
            "--retry",
            "20",
            "--retry-delay",
            "5",
            "--connect-timeout",
            "30",
            "--speed-limit",
            "1024",
            "--speed-time",
            "300",
            "--output",
            str(partial),
            url,
        ]
        if _curl_supports_retry_all_errors():
            command.insert(command.index("--retry-delay"), "--retry-all-errors")
        subprocess.run(command, check=True)
        try:
            _verify_file(partial, entry)
        except Exception:
            corrupt = partial.with_name(
                f"{partial.name}.corrupt.{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}"
            )
            os.replace(partial, corrupt)
            raise RuntimeError(
                f"Downloaded shard failed verification and was preserved as {corrupt}. "
                "Re-run the downloader to fetch a clean copy."
            )
    os.replace(partial, destination)
    _write_marker(root, destination, entry)
    return "downloaded"


def _remaining_download_bytes(root: Path, entries: Iterable[Mapping[str, Any]]) -> int:
    remaining = 0
    for entry in entries:
        destination = _safe_destination(root, str(entry["path"]))
        if destination.is_file() and destination.stat().st_size == int(entry["size"]):
            continue
        partial = destination.with_name(f"{destination.name}.part")
        partial_size = partial.stat().st_size if partial.is_file() else 0
        remaining += max(0, int(entry["size"]) - partial_size)
    return remaining


def download_snapshot(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = _load_download_manifest(manifest_path)
    root = Path(args.root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    entries = _selected_entries(manifest, args.split)

    remaining = _remaining_download_bytes(root, entries)
    free = shutil.disk_usage(root).free
    reserve = int(args.reserve_gib * 1024**3)
    _print(
        f"DOWNLOAD_PREFLIGHT root={root} files={len(entries)} "
        f"remaining_bytes={remaining} free_bytes={free} reserve_bytes={reserve}"
    )
    if free < remaining + reserve:
        raise RuntimeError(
            "Insufficient free space for remaining snapshot plus reserve: "
            f"free={free}, remaining={remaining}, reserve={reserve}."
        )

    counts: Dict[str, int] = {}
    failures: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_entry = {
            executor.submit(
                _download_one,
                root=root,
                endpoint=args.endpoint,
                manifest=manifest,
                entry=entry,
            ): entry
            for entry in entries
        }
        completed = 0
        for future in concurrent.futures.as_completed(future_to_entry):
            entry = future_to_entry[future]
            completed += 1
            try:
                outcome = future.result()
            except Exception as exc:
                failures.append(f"{entry['path']}: {exc}")
                _print(f"DOWNLOAD_ERROR path={entry['path']} error={exc}")
            else:
                counts[outcome] = counts.get(outcome, 0) + 1
                _print(
                    f"DOWNLOAD_PROGRESS completed={completed}/{len(entries)} "
                    f"outcome={outcome} path={entry['path']}"
                )
    if failures:
        raise RuntimeError(
            f"Snapshot download had {len(failures)} failure(s); first: {failures[0]}"
        )
    _print(f"SNAPSHOT_DOWNLOAD: PASS counts={json.dumps(counts, sort_keys=True)}")
    return 0


def verify_snapshot(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = _load_download_manifest(manifest_path)
    root = Path(args.root).expanduser().resolve()
    entries = _selected_entries(manifest, args.split)
    failures: List[str] = []

    def verify_entry(entry: Mapping[str, Any]) -> None:
        destination = _safe_destination(root, str(entry["path"]))
        marker = _marker_path(root, entry)
        if not args.rehash and destination.is_file() and _marker_matches(
            marker, destination, entry
        ):
            return
        _verify_file(destination, entry)
        _write_marker(root, destination, entry)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_entry = {
            executor.submit(verify_entry, entry): entry for entry in entries
        }
        completed = 0
        for future in concurrent.futures.as_completed(future_to_entry):
            entry = future_to_entry[future]
            completed += 1
            try:
                future.result()
            except Exception as exc:
                failures.append(f"{entry['path']}: {exc}")
                _print(f"VERIFY_ERROR path={entry['path']} error={exc}")
            else:
                if completed == len(entries) or completed % 32 == 0:
                    _print(f"VERIFY_PROGRESS completed={completed}/{len(entries)}")

    report = {
        "status": "PASS" if not failures else "FAIL",
        "verified_at_utc": _utc_now(),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "root": str(root),
        "resolved_revision": manifest["resolved_revision"],
        "files": len(entries),
        "bytes": sum(int(entry["size"]) for entry in entries),
        "rehash": bool(args.rehash),
        "failures": failures,
    }
    if args.report:
        _atomic_json(Path(args.report).expanduser().resolve(), report)
    if failures:
        raise RuntimeError(
            f"Snapshot verification had {len(failures)} failure(s); first: {failures[0]}"
        )
    _print(
        f"SNAPSHOT_VERIFY: PASS files={report['files']} bytes={report['bytes']} "
        f"rehash={report['rehash']}"
    )
    return 0


def _fingerprint_expected_golden(tokenizer_repo_id: str) -> Dict[str, str]:
    expected = {
        "raw_sha256": FINGERPRINT_GOLDEN["raw_sha256"],
        "text_sha256": FINGERPRINT_GOLDEN["text_sha256"],
    }
    token_golden = FINGERPRINT_TOKEN_GOLDENS.get(tokenizer_repo_id)
    if token_golden is not None:
        expected["token_sha256"] = token_golden
    return expected


def _fingerprint_contract(
    tokenizer_repo_id: str = T5_TOKENIZER_REPO_ID,
    tokenizer_revision: str = T5_TOKENIZER_PINNED_REVISION,
) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "dataset": {
            "repo_id": C4_REPO_ID,
            "config_name": C4_CONFIG_NAME,
            "revision": C4_PINNED_REVISION,
        },
        "tokenizer": {
            "repo_id": tokenizer_repo_id,
            "revision": tokenizer_revision,
            "use_fast": True,
            "max_length": FINGERPRINT_MAX_LENGTH,
            "truncation": True,
            "padding": "max_length",
        },
        "sample_count": FINGERPRINT_SAMPLE_COUNT,
        "shuffle_buffer_size": FINGERPRINT_SHUFFLE_BUFFER_SIZE,
        "cases": [dict(case) for case in FINGERPRINT_CASES],
        "canonicalization": {
            "raw": (
                "UTF-8 JSON list [text,timestamp,url] with ensure_ascii=false "
                "and separators=(',',':')"
            ),
            "text": "UTF-8 bytes of text",
            "token": (
                "UTF-8 JSON list [input_ids,attention_mask] with "
                "ensure_ascii=false and separators=(',',':')"
            ),
            "per_item": "SHA-256 of the channel's canonical bytes",
            "rolling": (
                "one SHA-256 per channel, updated for each zero-based item with "
                "uint64 little-endian index then the 32 per-item digest bytes"
            ),
        },
        "batch_contract": {
            "batch_sizes": [128, 32],
            "statement": (
                "Equality of all 256 ordered per-item token digests implies the "
                "same deterministic contiguous grouping into 2 batches of 128 "
                "or 8 batches of 32; batching is not part of the rolling hash."
            ),
        },
        "golden": {
            "case": FINGERPRINT_GOLDEN_CASE,
            **_fingerprint_expected_golden(tokenizer_repo_id),
        },
    }


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _plain_integer_list(value: Any, label: str) -> List[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"Tokenizer {label} must be a one-dimensional sequence.")
    if value and isinstance(value[0], (list, tuple)):
        raise TypeError(
            f"Tokenizer {label} is unexpectedly batched; audit items are tokenized singly."
        )
    result: List[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, numbers.Integral):
            raise TypeError(f"Tokenizer {label} contains a non-integer value.")
        result.append(int(item))
    return result


def _fingerprint_item(
    record: Mapping[str, Any],
    tokenizer: Any,
    *,
    max_length: int,
) -> Dict[str, bytes]:
    values: List[str] = []
    for field in ("text", "timestamp", "url"):
        if field not in record:
            raise ValueError(f"C4 record is missing required field {field!r}.")
        value = record[field]
        if not isinstance(value, str):
            raise TypeError(
                f"C4 record field {field!r} must be a string, got "
                f"{type(value).__name__}."
            )
        values.append(value)
    text, timestamp, url = values

    encoded = tokenizer(
        text,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_attention_mask=True,
    )
    try:
        input_ids = _plain_integer_list(encoded["input_ids"], "input_ids")
        attention_mask = _plain_integer_list(
            encoded["attention_mask"], "attention_mask"
        )
    except (KeyError, TypeError) as exc:
        if isinstance(exc, KeyError):
            raise ValueError(
                f"Tokenizer output is missing required field {exc.args[0]!r}."
            ) from exc
        raise
    if len(input_ids) != max_length or len(attention_mask) != max_length:
        raise ValueError(
            "Pinned tokenizer output must be padded to exactly "
            f"{max_length} tokens; got input_ids={len(input_ids)}, "
            f"attention_mask={len(attention_mask)}."
        )

    payloads = {
        "raw_sha256": _canonical_json_bytes([text, timestamp, url]),
        "text_sha256": text.encode("utf-8"),
        "token_sha256": _canonical_json_bytes([input_ids, attention_mask]),
    }
    return {name: hashlib.sha256(payload).digest() for name, payload in payloads.items()}


def fingerprint_c4_records(
    records: Iterable[Mapping[str, Any]],
    tokenizer: Any,
    *,
    sample_count: int = FINGERPRINT_SAMPLE_COUNT,
    max_length: int = FINGERPRINT_MAX_LENGTH,
) -> Dict[str, Any]:
    """Compute the canonical ordered C4 fingerprints without tensors or a model."""

    if sample_count < 1:
        raise ValueError("sample_count must be at least 1.")
    if max_length < 1:
        raise ValueError("max_length must be at least 1.")
    rolling = {name: hashlib.sha256() for name in FINGERPRINT_FIELDS}
    item_fingerprints: List[Dict[str, Any]] = []
    iterator = iter(records)
    for index in range(sample_count):
        try:
            record = next(iterator)
        except StopIteration as exc:
            raise RuntimeError(
                f"C4 stream ended after {index} items; expected {sample_count}."
            ) from exc
        if not isinstance(record, Mapping):
            raise TypeError(
                f"C4 item {index} must be a mapping, got {type(record).__name__}."
            )
        digests = _fingerprint_item(record, tokenizer, max_length=max_length)
        index_bytes = index.to_bytes(8, byteorder="little", signed=False)
        item_entry: Dict[str, Any] = {"index": index}
        for name in FINGERPRINT_FIELDS:
            digest = digests[name]
            rolling[name].update(index_bytes)
            rolling[name].update(digest)
            item_entry[name] = digest.hex()
        item_fingerprints.append(item_entry)
    return {
        "sample_count": sample_count,
        **{name: rolling[name].hexdigest() for name in FINGERPRINT_FIELDS},
        "items": item_fingerprints,
    }


def _configure_fingerprint_endpoint(endpoint: str) -> str:
    # This import is deliberately unrelated to mem_eff_pt.  c4_data.py was
    # loaded above as a standalone leaf module so its package __init__ (and
    # therefore the training/model stack) never executes on audit nodes.
    from hf_mirror_patch import configure_hf_mirror

    configured = configure_hf_mirror(endpoint, verbose=False)
    if not configured:
        raise RuntimeError("Could not configure a Hugging Face endpoint.")
    return configured


def _load_fingerprint_dependencies() -> tuple[Any, Any]:
    # Keep optional heavyweight libraries out of module import and out of
    # snapshot download/verification commands.  AutoTokenizer does not load a
    # language model and no return_tensors option is used by this audit.
    import datasets
    import transformers

    return datasets, transformers.AutoTokenizer


def _load_online_c4_split(datasets_module: Any, split: str) -> Any:
    return datasets_module.load_dataset(
        C4_REPO_ID,
        C4_CONFIG_NAME,
        split=split,
        streaming=True,
        revision=C4_PINNED_REVISION,
    )


def _assert_fast_tokenizer(tokenizer: Any) -> None:
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("The C4 fingerprint contract requires a fast tokenizer.")


def _audit_fingerprint_source(
    source_kind: str,
    args: argparse.Namespace,
    datasets_module: Any,
    auto_tokenizer: Any,
) -> Dict[str, Any]:
    if source_kind == "online":
        tokenizer = auto_tokenizer.from_pretrained(
            args.tokenizer_repo_id,
            revision=args.tokenizer_revision,
            model_max_length=FINGERPRINT_MAX_LENGTH,
            use_fast=True,
        )
        _assert_fast_tokenizer(tokenizer)
        dataset_metadata: Dict[str, Any] = {
            "repo_id": C4_REPO_ID,
            "config_name": C4_CONFIG_NAME,
            "resolved_revision": C4_PINNED_REVISION,
            "endpoint": args.endpoint,
        }
        tokenizer_metadata: Dict[str, Any] = {
            "repo_id": args.tokenizer_repo_id,
            "resolved_revision": args.tokenizer_revision,
            "location": "online",
        }

        def load_split(split: str) -> Any:
            return _load_online_c4_split(datasets_module, split)

    elif source_kind == "local":
        dataset_root = Path(args.dataset_root).expanduser().resolve()
        dataset_manifest_path = Path(args.dataset_manifest).expanduser().resolve()
        manifest, manifest_sha256 = load_c4_manifest(
            dataset_manifest_path,
            expected_revision=C4_PINNED_REVISION,
        )
        tokenizer_root, local_tokenizer_metadata = resolve_local_tokenizer_snapshot(
            args.tokenizer_root,
            args.tokenizer_manifest,
            expected_repo_id=args.tokenizer_repo_id,
            expected_revision=args.tokenizer_revision,
        )
        tokenizer = auto_tokenizer.from_pretrained(
            tokenizer_root,
            model_max_length=FINGERPRINT_MAX_LENGTH,
            use_fast=True,
            local_files_only=True,
        )
        _assert_fast_tokenizer(tokenizer)
        dataset_metadata = {
            "repo_id": manifest["repo_id"],
            "config_name": manifest["config_name"],
            "resolved_revision": manifest["resolved_revision"],
            "manifest": str(dataset_manifest_path),
            "manifest_sha256": manifest_sha256,
            "root": str(dataset_root),
        }
        tokenizer_metadata = {
            "repo_id": local_tokenizer_metadata["tokenizer_repo_id"],
            "resolved_revision": local_tokenizer_metadata[
                "tokenizer_resolved_revision"
            ],
            "manifest": str(Path(args.tokenizer_manifest).expanduser().resolve()),
            "manifest_sha256": local_tokenizer_metadata[
                "tokenizer_manifest_sha256"
            ],
            "root": tokenizer_root,
            "location": "local",
        }

        def load_split(split: str) -> Any:
            dataset, split_metadata = load_local_c4_split(
                datasets_module,
                dataset_root=dataset_root,
                manifest_path=dataset_manifest_path,
                split=split,
                expected_revision=C4_PINNED_REVISION,
            )
            dataset_metadata.update(split_metadata)
            return dataset

    else:
        raise ValueError(f"Unsupported fingerprint source: {source_kind!r}.")

    base_splits: Dict[str, Any] = {}
    case_results: Dict[str, Any] = {}
    for case in FINGERPRINT_CASES:
        split = str(case["split"])
        if split not in base_splits:
            base_splits[split] = load_split(split)
        stream = base_splits[split]
        if case["shuffled"]:
            stream = stream.shuffle(
                seed=int(case["seed"]),
                buffer_size=FINGERPRINT_SHUFFLE_BUFFER_SIZE,
            )
        _print(f"FINGERPRINT_PROGRESS source={source_kind} case={case['name']}")
        case_results[str(case["name"])] = {
            "split": split,
            "shuffled": bool(case["shuffled"]),
            "seed": case["seed"],
            **fingerprint_c4_records(
                stream,
                tokenizer,
                sample_count=FINGERPRINT_SAMPLE_COUNT,
                max_length=FINGERPRINT_MAX_LENGTH,
            ),
        }

    return {
        "source": source_kind,
        "dataset": dataset_metadata,
        "tokenizer": tokenizer_metadata,
        "cases": case_results,
    }


def _golden_comparison(
    sources: Mapping[str, Mapping[str, Any]],
    tokenizer_repo_id: str = T5_TOKENIZER_REPO_ID,
) -> Dict[str, Any]:
    expected = _fingerprint_expected_golden(tokenizer_repo_id)
    by_source: Dict[str, Any] = {}
    overall = True
    for source_name, source in sources.items():
        actual_case = source["cases"][FINGERPRINT_GOLDEN_CASE]
        mismatches = [
            name
            for name, expected_value in expected.items()
            if actual_case.get(name) != expected_value
        ]
        passed = not mismatches
        overall = overall and passed
        by_source[source_name] = {
            "status": "PASS" if passed else "FAIL",
            "mismatched_fields": mismatches,
            "actual": {name: actual_case.get(name) for name in FINGERPRINT_FIELDS},
        }
    return {
        "status": "PASS" if overall else "FAIL",
        "case": FINGERPRINT_GOLDEN_CASE,
        "expected": expected,
        "sources": by_source,
    }


def _first_item_mismatch(
    left_items: Any,
    right_items: Any,
) -> Dict[str, Any] | None:
    if not isinstance(left_items, list) or not isinstance(right_items, list):
        return {"index": None, "fields": ["items_missing"]}
    common = min(len(left_items), len(right_items))
    for index in range(common):
        left = left_items[index]
        right = right_items[index]
        if left != right:
            fields = [
                field
                for field in ("index", *FINGERPRINT_FIELDS)
                if not isinstance(left, Mapping)
                or not isinstance(right, Mapping)
                or left.get(field) != right.get(field)
            ]
            return {"index": index, "fields": fields}
    if len(left_items) != len(right_items):
        return {"index": common, "fields": ["items_length"]}
    return None


def _compare_fingerprint_sources(
    left_name: str,
    left: Mapping[str, Any],
    right_name: str,
    right: Mapping[str, Any],
) -> Dict[str, Any]:
    cases: Dict[str, Any] = {}
    overall = True
    for case in FINGERPRINT_CASES:
        name = str(case["name"])
        left_case = left.get("cases", {}).get(name)
        right_case = right.get("cases", {}).get(name)
        if not isinstance(left_case, Mapping) or not isinstance(right_case, Mapping):
            mismatches = ["case_missing"]
            first_item = {"index": None, "fields": ["case_missing"]}
        else:
            mismatches = []
            for metadata_field in ("split", "shuffled", "seed", "sample_count"):
                if left_case.get(metadata_field) != right_case.get(metadata_field):
                    mismatches.append(metadata_field)
            mismatches.extend(
                field
                for field in FINGERPRINT_FIELDS
                if left_case.get(field) != right_case.get(field)
            )
            first_item = _first_item_mismatch(
                left_case.get("items"), right_case.get("items")
            )
            if first_item is not None and "items" not in mismatches:
                mismatches.append("items")
        passed = not mismatches
        overall = overall and passed
        cases[name] = {
            "status": "PASS" if passed else "FAIL",
            "mismatched_fields": mismatches,
            "first_item_mismatch": first_item,
        }
    return {
        "status": "PASS" if overall else "FAIL",
        "left": left_name,
        "right": right_name,
        "cases": cases,
    }


def _validate_fingerprint_source_shape(source: Mapping[str, Any]) -> None:
    cases = source.get("cases")
    if not isinstance(cases, Mapping):
        raise ValueError("Fingerprint source contains no cases object.")
    expected_names = [str(case["name"]) for case in FINGERPRINT_CASES]
    if set(cases) != set(expected_names):
        raise ValueError("Fingerprint source case names do not match the contract.")
    for case in FINGERPRINT_CASES:
        name = str(case["name"])
        actual = cases[name]
        if not isinstance(actual, Mapping):
            raise ValueError(f"Fingerprint case {name!r} must be an object.")
        for field in ("split", "shuffled", "seed"):
            if actual.get(field) != case[field]:
                raise ValueError(
                    f"Fingerprint case {name!r} has invalid {field}: "
                    f"{actual.get(field)!r}."
                )
        if actual.get("sample_count") != FINGERPRINT_SAMPLE_COUNT:
            raise ValueError(f"Fingerprint case {name!r} has an invalid sample count.")
        for field in FINGERPRINT_FIELDS:
            value = actual.get(field)
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError(
                    f"Fingerprint case {name!r} has invalid {field}."
                )
        items = actual.get("items")
        if not isinstance(items, list) or len(items) != FINGERPRINT_SAMPLE_COUNT:
            raise ValueError(
                f"Fingerprint case {name!r} must contain exactly "
                f"{FINGERPRINT_SAMPLE_COUNT} item digests."
            )
        for index, item in enumerate(items):
            if not isinstance(item, Mapping) or item.get("index") != index:
                raise ValueError(
                    f"Fingerprint case {name!r} has invalid item index {index}."
                )
            for field in FINGERPRINT_FIELDS:
                value = item.get(field)
                if not isinstance(value, str) or re.fullmatch(
                    r"[0-9a-f]{64}", value
                ) is None:
                    raise ValueError(
                        f"Fingerprint case {name!r} item {index} has invalid {field}."
                    )


def _load_fingerprint_reference(
    path: Path, args: argparse.Namespace | None = None
) -> tuple[Dict[str, Any], str, str]:
    tokenizer_repo_id = (
        T5_TOKENIZER_REPO_ID
        if args is None
        else getattr(args, "tokenizer_repo_id", T5_TOKENIZER_REPO_ID)
    )
    tokenizer_revision = (
        T5_TOKENIZER_PINNED_REVISION
        if args is None
        else getattr(args, "tokenizer_revision", T5_TOKENIZER_PINNED_REVISION)
    )
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Fingerprint reference report must be a JSON object.")
    if payload.get("status") != "PASS":
        raise ValueError("Fingerprint reference report status must be PASS.")
    if payload.get("kind") != "c4_stream_fingerprint_reference":
        raise ValueError("Fingerprint reference report has the wrong kind.")
    if payload.get("mode") != "online-reference":
        raise ValueError("Fingerprint reference report must use online-reference mode.")
    if payload.get("comparison_performed") is not False:
        raise ValueError("Fingerprint reference report must be a capture, not a comparison.")
    if payload.get("contract") != _fingerprint_contract(
        tokenizer_repo_id, tokenizer_revision
    ):
        raise ValueError("Fingerprint reference report contract does not match this audit.")
    sources = payload.get("sources")
    if not isinstance(sources, Mapping):
        raise ValueError("Fingerprint reference report contains no sources.")
    if not isinstance(sources.get("online"), Mapping):
        raise ValueError("Fingerprint reference report has no online source.")
    source = dict(sources["online"])
    _validate_fingerprint_source_shape(source)
    if _golden_comparison(
        {"online": source}, tokenizer_repo_id
    )["status"] != "PASS":
        raise ValueError("Fingerprint reference report does not match the pinned golden.")
    return source, "online", sha256_file(path)


def _fingerprint_mode_sources(mode: str) -> tuple[str, ...]:
    if mode == "online-reference":
        return ("online",)
    if mode == "local-check":
        return ("local",)
    if mode == "combined":
        return ("online", "local")
    raise ValueError(f"Unsupported fingerprint mode: {mode!r}.")


def _validate_fingerprint_args(args: argparse.Namespace) -> None:
    if not hasattr(args, "tokenizer_repo_id"):
        args.tokenizer_repo_id = T5_TOKENIZER_REPO_ID
    if not hasattr(args, "tokenizer_revision"):
        args.tokenizer_revision = T5_TOKENIZER_PINNED_REVISION
    if not args.tokenizer_repo_id:
        raise ValueError("--tokenizer-repo-id must not be empty.")
    _require_full_revision(args.tokenizer_revision, "tokenizer revision")
    local_required = args.mode in ("local-check", "combined")
    if local_required:
        missing = [
            option
            for option in (
                "dataset_root",
                "dataset_manifest",
                "tokenizer_root",
                "tokenizer_manifest",
            )
            if not getattr(args, option)
        ]
        if missing:
            raise ValueError(
                "Fingerprint mode requires local snapshot options: "
                + ", ".join(f"--{name.replace('_', '-')}" for name in missing)
            )
    if args.mode == "local-check" and not args.reference_report:
        raise ValueError("local-check requires --reference-report.")
    if args.mode == "local-check":
        missing_offline = [
            name
            for name in FINGERPRINT_OFFLINE_ENV
            if os.environ.get(name, "").strip().lower()
            not in {"1", "true", "yes", "on"}
        ]
        if missing_offline:
            raise ValueError(
                "local-check must run with offline mode enabled: "
                + ", ".join(missing_offline)
            )
    if args.mode != "local-check" and args.reference_report:
        raise ValueError("--reference-report is only valid with --mode local-check.")
    report = Path(args.report).expanduser().resolve()
    if args.reference_report:
        reference = Path(args.reference_report).expanduser().resolve()
        if report == reference:
            raise ValueError("--report must differ from --reference-report.")


def _validate_fingerprint_output_path(args: argparse.Namespace) -> None:
    """Prevent the initial stale-PASS invalidation from overwriting an input."""

    report = Path(args.report).expanduser().resolve()
    input_options = (
        "reference_report",
        "dataset_manifest",
        "tokenizer_manifest",
    )
    for option in input_options:
        value = getattr(args, option, None)
        if value and report == Path(value).expanduser().resolve():
            raise ValueError(
                f"--report must differ from --{option.replace('_', '-')} to "
                "avoid overwriting an audit input."
            )


def _fingerprint_report_base(args: argparse.Namespace) -> Dict[str, Any]:
    reference_mode = args.mode == "online-reference"
    tokenizer_repo_id = getattr(args, "tokenizer_repo_id", T5_TOKENIZER_REPO_ID)
    tokenizer_revision = getattr(
        args, "tokenizer_revision", T5_TOKENIZER_PINNED_REVISION
    )
    return {
        "schema_version": 1,
        "kind": (
            "c4_stream_fingerprint_reference"
            if reference_mode
            else "c4_stream_equivalence"
        ),
        "mode": args.mode,
        "status": "FAIL",
        "comparison_requested": not reference_mode,
        "comparison_performed": False,
        "equivalent": None,
        "started_at_utc": _utc_now(),
        "completed_at_utc": None,
        "contract": _fingerprint_contract(
            tokenizer_repo_id, tokenizer_revision
        ),
        "runtime": {
            "python": sys.version.split()[0],
            "datasets": None,
            "transformers": None,
            "tokenizers": None,
            "offline_environment": {
                name: os.environ.get(name) for name in FINGERPRINT_OFFLINE_ENV
            },
        },
        "sources": {},
        "comparisons": {},
        "errors": [
            {
                "type": "IncompleteAudit",
                "message": "Audit started but has not completed.",
            }
        ],
    }


def run_fingerprint_audit(args: argparse.Namespace) -> int:
    _validate_fingerprint_output_path(args)
    report_path = Path(args.report).expanduser().resolve()
    report = _fingerprint_report_base(args)
    # Invalidate any stale PASS before opening a stream.  If the process is
    # interrupted, the formal preflight sees this atomic FAIL, never an old PASS.
    _atomic_json(report_path, report)

    try:
        _validate_fingerprint_args(args)
        saved_reference = None
        if args.mode == "local-check":
            reference_path = Path(args.reference_report).expanduser().resolve()
            saved_reference = _load_fingerprint_reference(reference_path, args)
        if "online" in _fingerprint_mode_sources(args.mode):
            args.endpoint = _configure_fingerprint_endpoint(args.endpoint)
        datasets_module, auto_tokenizer = _load_fingerprint_dependencies()
        try:
            tokenizers_version = __import__("tokenizers").__version__
        except (ImportError, AttributeError):
            tokenizers_version = "unavailable"
        report["runtime"] = {
            "python": sys.version.split()[0],
            "datasets": getattr(datasets_module, "__version__", "unknown"),
            "transformers": __import__("transformers").__version__,
            "tokenizers": tokenizers_version,
            "offline_environment": {
                name: os.environ.get(name) for name in FINGERPRINT_OFFLINE_ENV
            },
        }
        sources = {
            source: _audit_fingerprint_source(
                source, args, datasets_module, auto_tokenizer
            )
            for source in _fingerprint_mode_sources(args.mode)
        }
        report["sources"] = sources
        golden = _golden_comparison(sources, args.tokenizer_repo_id)
        report["comparisons"]["golden"] = golden
        checks_pass = golden["status"] == "PASS"

        if args.mode == "combined":
            comparison = _compare_fingerprint_sources(
                "online", sources["online"], "local", sources["local"]
            )
            report["comparisons"]["online_vs_local"] = comparison
            report["comparison_performed"] = True
            report["equivalent"] = comparison["status"] == "PASS"
            checks_pass = checks_pass and bool(report["equivalent"])
        elif args.mode == "local-check":
            reference_path = Path(args.reference_report).expanduser().resolve()
            if saved_reference is None:
                raise AssertionError("local-check reference was not loaded.")
            reference, reference_source, reference_sha256 = saved_reference
            comparison = _compare_fingerprint_sources(
                f"reference:{reference_source}",
                reference,
                "local",
                sources["local"],
            )
            report["reference"] = {
                "path": str(reference_path),
                "sha256": reference_sha256,
                "selected_source": reference_source,
            }
            report["comparisons"]["reference_vs_local"] = comparison
            report["comparison_performed"] = True
            report["equivalent"] = comparison["status"] == "PASS"
            checks_pass = checks_pass and bool(report["equivalent"])

        report["errors"] = []
        report["status"] = "PASS" if checks_pass else "FAIL"
    except Exception as exc:
        report["status"] = "FAIL"
        report["equivalent"] = None
        report["errors"] = [
            {"type": type(exc).__name__, "message": str(exc)}
        ]
        _print(f"C4_STREAM_FINGERPRINT: FAIL error={type(exc).__name__}: {exc}")
    finally:
        report["completed_at_utc"] = _utc_now()
        _atomic_json(report_path, report)

    if report["status"] == "PASS":
        _print(
            f"C4_STREAM_FINGERPRINT: PASS mode={args.mode} report={report_path}"
        )
        return 0
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_c4 = subparsers.add_parser(
        "export-c4-manifest", help="Export the datasets-builder-ordered C4 manifest."
    )
    export_c4.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    export_c4.add_argument("--revision", default=C4_PINNED_REVISION)
    export_c4.add_argument("--output", required=True)
    export_c4.set_defaults(handler=export_c4_manifest)

    export_tokenizer = subparsers.add_parser(
        "export-tokenizer-manifest", help="Export a minimal pinned tokenizer manifest."
    )
    export_tokenizer.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    export_tokenizer.add_argument("--repo-id", default=T5_TOKENIZER_REPO_ID)
    export_tokenizer.add_argument("--revision", default=T5_TOKENIZER_PINNED_REVISION)
    export_tokenizer.add_argument(
        "--file",
        action="append",
        help=(
            "Repo-relative tokenizer file to include. Repeat for custom repos; "
            "known T5/Qwen3 repos use their registered contract by default."
        ),
    )
    export_tokenizer.add_argument("--output", required=True)
    export_tokenizer.set_defaults(handler=export_tokenizer_manifest)

    download = subparsers.add_parser(
        "download", help="Resume and verify all files selected from a snapshot manifest."
    )
    download.add_argument("--manifest", required=True)
    download.add_argument("--root", required=True)
    download.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    download.add_argument("--workers", type=int, default=2)
    download.add_argument("--reserve-gib", type=float, default=80.0)
    download.add_argument("--split", action="append")
    download.set_defaults(handler=download_snapshot)

    verify = subparsers.add_parser(
        "verify", help="Verify local files against the immutable Hub manifest."
    )
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--root", required=True)
    verify.add_argument("--workers", type=int, default=2)
    verify.add_argument("--split", action="append")
    verify.add_argument("--rehash", action="store_true")
    verify.add_argument("--report")
    verify.set_defaults(handler=verify_snapshot)

    fingerprint = subparsers.add_parser(
        "audit-stream",
        aliases=["fingerprint", "audit-stream-equivalence"],
        help=(
            "Capture or compare canonical no-model C4 stream fingerprints."
        ),
    )
    fingerprint.add_argument(
        "--mode",
        required=True,
        choices=(
            "online-reference",
            "local-check",
            "combined",
        ),
        help=(
            "Capture one source, compare an offline local source with a saved "
            "reference, or compare online and local streams in one process."
        ),
    )
    fingerprint.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help="Hugging Face endpoint used only by online-reference/combined.",
    )
    fingerprint.add_argument(
        "--tokenizer-repo-id",
        default=T5_TOKENIZER_REPO_ID,
        help="Pinned tokenizer repository used by both online and local sources.",
    )
    fingerprint.add_argument(
        "--tokenizer-revision",
        default=T5_TOKENIZER_PINNED_REVISION,
        help="Full immutable tokenizer commit used by both sources.",
    )
    fingerprint.add_argument("--dataset-root")
    fingerprint.add_argument("--dataset-manifest")
    fingerprint.add_argument("--tokenizer-root")
    fingerprint.add_argument("--tokenizer-manifest")
    fingerprint.add_argument(
        "--reference-report",
        help="PASS reference JSON consumed by offline local-check.",
    )
    fingerprint.add_argument("--report", required=True)
    fingerprint.set_defaults(handler=run_fingerprint_audit)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(args, "workers") and args.workers < 1:
        raise ValueError("--workers must be at least 1.")
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
