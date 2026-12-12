"""Pinned, manifest-backed C4 streaming helpers.

The training pipeline historically used ``datasets.load_dataset`` with
``streaming=True``.  These helpers only replace the location from which the
JSON-gzip shards are opened; shuffling, distributed splitting, tokenization,
and batching remain in ``torchrun_main_DDP.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Mapping, Tuple


C4_REPO_ID = "allenai/c4"
C4_CONFIG_NAME = "en"
C4_PINNED_REVISION = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
C4_EXPECTED_SHARDS = {"train": 1024, "validation": 8}
C4_MANIFEST_SCHEMA_VERSION = 1
T5_TOKENIZER_REPO_ID = "google-t5/t5-base"
T5_TOKENIZER_PINNED_REVISION = "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"
T5_TOKENIZER_FILES = ("config.json", "spiece.model", "tokenizer.json")
QWEN3_TOKENIZER_REPO_ID = "Qwen/Qwen3-0.6B-Base"
QWEN3_TOKENIZER_PINNED_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
QWEN3_TOKENIZER_FILES = (
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
TOKENIZER_FILES_BY_REPO = {
    T5_TOKENIZER_REPO_ID: T5_TOKENIZER_FILES,
    QWEN3_TOKENIZER_REPO_ID: QWEN3_TOKENIZER_FILES,
}


def sha256_file(path: os.PathLike[str] | str, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _manifest_entries_digest(payload: Mapping[str, Any]) -> str:
    identity = {
        "repo_type": payload.get("repo_type"),
        "repo_id": payload.get("repo_id"),
        "config_name": payload.get("config_name"),
        "resolved_revision": payload.get("resolved_revision"),
        "files": payload.get("files"),
    }
    return _canonical_json_sha256(identity)


def manifest_entries_sha256(payload: Mapping[str, Any]) -> str:
    """Hash the ordered shard contract, excluding generation timestamps."""

    return _manifest_entries_digest(payload)


def validate_c4_manifest(
    payload: Mapping[str, Any],
    *,
    expected_revision: str | None = None,
) -> Dict[str, Any]:
    """Validate and normalize a C4 manifest without touching shard contents."""

    if payload.get("schema_version") != C4_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported C4 manifest schema_version: "
            f"{payload.get('schema_version')!r}"
        )
    if payload.get("repo_type") != "dataset":
        raise ValueError("C4 manifest repo_type must be 'dataset'.")
    if payload.get("repo_id") != C4_REPO_ID:
        raise ValueError(
            f"C4 manifest repo_id must be {C4_REPO_ID!r}, got "
            f"{payload.get('repo_id')!r}."
        )
    if payload.get("config_name") != C4_CONFIG_NAME:
        raise ValueError(
            f"C4 manifest config_name must be {C4_CONFIG_NAME!r}, got "
            f"{payload.get('config_name')!r}."
        )

    revision = payload.get("resolved_revision")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("C4 manifest must contain a full 40-character revision.")
    if expected_revision is not None and revision != expected_revision:
        raise ValueError(
            "C4 manifest revision mismatch: "
            f"manifest={revision!r}, expected={expected_revision!r}."
        )

    files = payload.get("files")
    if not isinstance(files, list):
        raise ValueError("C4 manifest files must be a list.")

    normalized_files: List[Dict[str, Any]] = []
    seen_paths = set()
    seen_orders = set()
    by_split: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "validation": [],
    }
    for raw_entry in files:
        if not isinstance(raw_entry, Mapping):
            raise ValueError("Every C4 manifest file entry must be an object.")
        entry = dict(raw_entry)
        split = entry.get("split")
        if split not in C4_EXPECTED_SHARDS:
            raise ValueError(f"Unexpected C4 split in manifest: {split!r}.")
        try:
            order = int(entry["order"])
            shard_index = int(entry["shard_index"])
            size = int(entry["size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric C4 manifest entry: {entry!r}") from exc
        relative_path = entry.get("path")
        sha256 = entry.get("sha256")
        if not isinstance(relative_path, str) or not relative_path:
            raise ValueError(f"Invalid C4 manifest path: {relative_path!r}.")
        posix_path = PurePosixPath(relative_path)
        if posix_path.is_absolute() or ".." in posix_path.parts:
            raise ValueError(f"Unsafe C4 manifest path: {relative_path!r}.")
        if not isinstance(sha256, str) or re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
            raise ValueError(f"Missing LFS SHA256 for {relative_path!r}.")
        if size <= 0:
            raise ValueError(f"Invalid size for {relative_path!r}: {size}.")
        if relative_path in seen_paths:
            raise ValueError(f"Duplicate C4 manifest path: {relative_path!r}.")
        if order in seen_orders:
            raise ValueError(f"Duplicate C4 manifest order: {order}.")
        seen_paths.add(relative_path)
        seen_orders.add(order)
        expected_filename = (
            f"en/c4-{split}.{shard_index:05d}-of-"
            f"{C4_EXPECTED_SHARDS[split]:05d}.json.gz"
        )
        if relative_path != expected_filename:
            raise ValueError(
                f"C4 manifest path/index mismatch: path={relative_path!r}, "
                f"expected={expected_filename!r}."
            )
        entry.update(
            {
                "order": order,
                "shard_index": shard_index,
                "size": size,
                "path": relative_path,
            }
        )
        normalized_files.append(entry)
        by_split[split].append(entry)

    expected_total = sum(C4_EXPECTED_SHARDS.values())
    if len(normalized_files) != expected_total:
        raise ValueError(
            f"C4 manifest has {len(normalized_files)} files; expected {expected_total}."
        )
    if [entry["order"] for entry in normalized_files] != list(range(expected_total)):
        raise ValueError("C4 manifest global file order is not contiguous.")
    if payload.get("expected_shards") != C4_EXPECTED_SHARDS:
        raise ValueError(
            "C4 manifest expected_shards mismatch: "
            f"{payload.get('expected_shards')!r}."
        )
    actual_total_bytes = sum(entry["size"] for entry in normalized_files)
    if payload.get("total_bytes") != actual_total_bytes:
        raise ValueError(
            "C4 manifest total_bytes mismatch: "
            f"manifest={payload.get('total_bytes')!r}, actual={actual_total_bytes}."
        )

    global_offset = 0
    for split, expected_count in C4_EXPECTED_SHARDS.items():
        split_files = by_split[split]
        if len(split_files) != expected_count:
            raise ValueError(
                f"C4 {split} manifest has {len(split_files)} files; "
                f"expected {expected_count}."
            )
        if [entry["shard_index"] for entry in split_files] != list(
            range(expected_count)
        ):
            raise ValueError(f"C4 {split} shard order is not contiguous.")
        if [entry["order"] for entry in split_files] != list(
            range(global_offset, global_offset + expected_count)
        ):
            raise ValueError(f"C4 {split} global order is not contiguous.")
        global_offset += expected_count

    normalized = dict(payload)
    normalized["files"] = normalized_files
    expected_entries_digest = payload.get("ordered_entries_sha256")
    actual_entries_digest = _manifest_entries_digest(normalized)
    if expected_entries_digest != actual_entries_digest:
        raise ValueError(
            "C4 manifest ordered_entries_sha256 mismatch: "
            f"manifest={expected_entries_digest!r}, actual={actual_entries_digest!r}."
        )
    return normalized


def load_c4_manifest(
    manifest_path: os.PathLike[str] | str,
    *,
    expected_revision: str | None = None,
) -> Tuple[Dict[str, Any], str]:
    path = Path(manifest_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return (
        validate_c4_manifest(payload, expected_revision=expected_revision),
        sha256_file(path),
    )


def resolve_local_c4_files(
    dataset_root: os.PathLike[str] | str,
    manifest_path: os.PathLike[str] | str,
    split: str,
    *,
    expected_revision: str | None = None,
    verify_sizes: bool = True,
    allow_partial_train: bool = False,
) -> Tuple[List[str], Dict[str, Any]]:
    """Return manifest-ordered local shard paths after strict completeness checks."""

    if split not in C4_EXPECTED_SHARDS:
        raise ValueError(f"Unsupported C4 split: {split!r}.")
    root = Path(dataset_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"C4 dataset root does not exist: {root}")

    manifest, manifest_sha256 = load_c4_manifest(
        manifest_path,
        expected_revision=expected_revision,
    )
    paths: List[str] = []
    selected_entries = []
    for entry in manifest["files"]:
        if entry["split"] != split:
            continue
        path = (root / entry["path"]).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"C4 shard escapes dataset root: {path}") from exc
        if not path.is_file():
            if allow_partial_train and split == "train":
                continue
            raise FileNotFoundError(f"Missing C4 {split} shard: {path}")
        if verify_sizes:
            actual_size = path.stat().st_size
            if actual_size != entry["size"]:
                raise ValueError(
                    f"C4 shard size mismatch for {path}: "
                    f"actual={actual_size}, expected={entry['size']}."
                )
        paths.append(str(path))
        selected_entries.append(entry)

    expected_count = C4_EXPECTED_SHARDS[split]
    if not paths or (len(paths) != expected_count and not (allow_partial_train and split == "train")):
        raise ValueError(
            f"Resolved {len(paths)} local C4 {split} shards; expected {expected_count}."
        )
    metadata = {
        "dataset_repo_id": manifest["repo_id"],
        "dataset_config_name": manifest["config_name"],
        "dataset_resolved_revision": manifest["resolved_revision"],
        "dataset_manifest_sha256": manifest_sha256,
        f"dataset_{split}_shards": len(paths),
        f"dataset_{split}_scope": "local_available_shards" if len(paths) != expected_count else "full",
        f"dataset_{split}_selected_paths": [entry["path"] for entry in selected_entries],
        f"dataset_{split}_bytes": sum(
            entry["size"]
            for entry in selected_entries
        ),
    }
    return paths, metadata


def load_local_c4_split(
    datasets_module: Any,
    *,
    dataset_root: os.PathLike[str] | str,
    manifest_path: os.PathLike[str] | str,
    split: str,
    expected_revision: str | None = None,
    allow_partial_train: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Open local gzip shards lazily with the Hugging Face JSON streaming loader."""

    paths, metadata = resolve_local_c4_files(
        dataset_root,
        manifest_path,
        split,
        expected_revision=expected_revision,
        verify_sizes=True,
        allow_partial_train=allow_partial_train,
    )
    features = datasets_module.Features(
        {
            "text": datasets_module.Value("string"),
            "timestamp": datasets_module.Value("string"),
            "url": datasets_module.Value("string"),
        }
    )
    dataset = datasets_module.load_dataset(
        "json",
        data_files={split: paths},
        split=split,
        streaming=True,
        features=features,
    )
    return dataset, metadata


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


def validate_tokenizer_manifest(
    payload: Mapping[str, Any],
    *,
    expected_repo_id: str | None = None,
    expected_revision: str | None = None,
) -> Dict[str, Any]:
    """Validate a pinned tokenizer manifest without touching local files."""

    if payload.get("schema_version") != 1 or payload.get("kind") != "tokenizer_snapshot":
        raise ValueError("Unsupported tokenizer snapshot manifest.")
    if payload.get("repo_type") != "model":
        raise ValueError("Tokenizer manifest repo_type must be 'model'.")
    repo_id = payload.get("repo_id")
    if not isinstance(repo_id, str) or not repo_id:
        raise ValueError("Tokenizer manifest must contain a non-empty repo_id.")
    if expected_repo_id is not None and repo_id != expected_repo_id:
        raise ValueError(
            f"Tokenizer repo mismatch: {repo_id!r}, expected {expected_repo_id!r}."
        )
    revision = payload.get("resolved_revision")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Tokenizer manifest must contain a full 40-character revision.")
    if expected_revision is not None and revision != expected_revision:
        raise ValueError(
            f"Tokenizer revision mismatch: manifest={revision!r}, "
            f"expected={expected_revision!r}."
        )

    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Tokenizer manifest contains no files.")
    if not all(isinstance(entry, Mapping) for entry in files):
        raise ValueError("Every tokenizer manifest file entry must be an object.")
    try:
        orders = [int(entry.get("order", -1)) for entry in files]
    except (TypeError, ValueError) as exc:
        raise ValueError("Tokenizer manifest order values must be integers.") from exc
    if orders != list(range(len(files))):
        raise ValueError("Tokenizer manifest order is not contiguous.")
    paths = [entry.get("path") for entry in files]
    if not all(isinstance(path, str) and path for path in paths):
        raise ValueError("Tokenizer manifest paths must be non-empty strings.")
    if len(set(paths)) != len(paths):
        raise ValueError("Tokenizer manifest contains duplicate paths.")
    required_files = TOKENIZER_FILES_BY_REPO.get(repo_id)
    if required_files is not None and paths != list(required_files):
        raise ValueError(
            "Tokenizer manifest file order/content does not match the pinned "
            f"contract for {repo_id!r}."
        )

    normalized_files: List[Dict[str, Any]] = []
    for raw_entry in files:
        entry = dict(raw_entry)
        relative_path = entry.get("path")
        if not isinstance(relative_path, str) or not relative_path:
            raise ValueError(f"Invalid tokenizer manifest path: {relative_path!r}.")
        posix_path = PurePosixPath(relative_path)
        if posix_path.is_absolute() or ".." in posix_path.parts:
            raise ValueError(f"Unsafe tokenizer manifest path: {relative_path!r}.")
        try:
            size = int(entry["size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid tokenizer file size: {entry!r}") from exc
        if size <= 0:
            raise ValueError(f"Invalid tokenizer file size for {relative_path!r}: {size}.")
        sha256 = entry.get("sha256")
        blob_id = entry.get("blob_id")
        if sha256 is not None and re.fullmatch(r"[0-9a-f]{64}", str(sha256)) is None:
            raise ValueError(f"Invalid tokenizer SHA256 for {relative_path!r}.")
        if sha256 is None and (
            not isinstance(blob_id, str)
            or re.fullmatch(r"[0-9a-f]{40}", blob_id) is None
        ):
            raise ValueError(f"Tokenizer blob_id is invalid for {relative_path!r}.")
        entry["size"] = size
        normalized_files.append(entry)

    normalized = dict(payload)
    normalized["files"] = normalized_files
    if payload.get("ordered_entries_sha256") != manifest_entries_sha256(normalized):
        raise ValueError("Tokenizer manifest ordered_entries_sha256 mismatch.")
    if payload.get("total_bytes") != sum(entry["size"] for entry in normalized_files):
        raise ValueError("Tokenizer manifest total_bytes mismatch.")
    return normalized


def resolve_local_tokenizer_snapshot(
    tokenizer_root: os.PathLike[str] | str,
    manifest_path: os.PathLike[str] | str,
    *,
    expected_repo_id: str = T5_TOKENIZER_REPO_ID,
    expected_revision: str = T5_TOKENIZER_PINNED_REVISION,
) -> Tuple[str, Dict[str, Any]]:
    """Validate a pinned tokenizer snapshot and return its local directory."""

    root = Path(tokenizer_root).expanduser().resolve()
    manifest_file = Path(manifest_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Tokenizer root does not exist: {root}")
    with manifest_file.open("r", encoding="utf-8") as handle:
        payload = validate_tokenizer_manifest(
            json.load(handle),
            expected_repo_id=expected_repo_id,
            expected_revision=expected_revision,
        )

    revision = payload["resolved_revision"]
    files = payload["files"]
    for entry in files:
        relative_path = str(entry["path"])
        path = (root / relative_path).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Tokenizer file escapes snapshot root: {path}") from exc
        if not path.is_file():
            raise FileNotFoundError(f"Missing tokenizer file: {path}")
        size = int(entry["size"])
        if path.stat().st_size != size:
            raise ValueError(f"Tokenizer file size mismatch: {path}")
        expected_sha256 = entry.get("sha256")
        if expected_sha256:
            if sha256_file(path) != expected_sha256:
                raise ValueError(f"Tokenizer SHA256 mismatch: {path}")
        else:
            expected_blob_id = entry.get("blob_id")
            if not isinstance(expected_blob_id, str) or re.fullmatch(
                r"[0-9a-f]{40}", expected_blob_id
            ) is None:
                raise ValueError(f"Tokenizer blob_id is invalid for {path}")
            if _git_blob_sha1(path, size) != expected_blob_id:
                raise ValueError(f"Tokenizer Git blob SHA1 mismatch: {path}")

    return str(root), {
        "tokenizer_repo_id": payload["repo_id"],
        "tokenizer_resolved_revision": revision,
        "tokenizer_manifest_sha256": sha256_file(manifest_file),
        "tokenizer_ordered_entries_sha256": payload["ordered_entries_sha256"],
    }
