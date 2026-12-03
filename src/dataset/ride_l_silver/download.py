"""Temporary access to the published RIDE Silver dataset."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

from huggingface_hub import snapshot_download


@contextmanager
def downloaded_silver(tmp_root: Path = Path("tmp")) -> Iterator[Path]:
    """Yield a downloaded Silver directory and remove it after use.

    The temporary directory is removed even if a later processing stage fails.
    An existing ``tmp_root`` and its other contents are left untouched.
    """
    tmp_root = Path(tmp_root)
    created_tmp_root = not tmp_root.exists()
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        with TemporaryDirectory(prefix="ride-silver-", dir=tmp_root) as tmp_dir:
            silver_dir = Path(tmp_dir) / "silver"
            snapshot_download(
                repo_id="orailix/ride-silver",
                repo_type="dataset",
                local_dir=silver_dir,
            )
            yield silver_dir
    finally:
        if created_tmp_root:
            try:
                tmp_root.rmdir()
            except OSError:
                pass
