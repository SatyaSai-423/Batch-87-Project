"""Canonical content identity helpers for configured dataset files."""

from __future__ import annotations

import hashlib
from pathlib import Path


def dataset_content_hash(dataset_path: str | Path) -> str:
	"""Return a SHA-256 identity of the configured dataset file bytes."""
	digest = hashlib.sha256()
	with Path(dataset_path).open("rb") as dataset_file:
		for chunk in iter(lambda: dataset_file.read(1024 * 1024), b""):
			digest.update(chunk)
	return f"sha256:{digest.hexdigest()}"
