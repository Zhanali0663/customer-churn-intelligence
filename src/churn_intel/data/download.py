"""Download the raw dataset with integrity verification (pinned URL + SHA-256)."""

from __future__ import annotations

import hashlib
import logging
import shutil
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    """Fetch ``url`` into ``dest`` unless a verified copy already exists.

    Raises ``ValueError`` if the checksum does not match: silently training on a changed
    upstream file is how irreproducible results happen.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        log.info("downloading %s", url)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(dest)
    actual = sha256_of(dest)
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        raise ValueError(f"checksum mismatch for {dest}: {actual} != {expected_sha256}")
    log.info("dataset ready: %s (sha256=%s)", dest, actual)
    return dest
