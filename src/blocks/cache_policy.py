"""Bounded eviction for reproducible state caches; never scan datasets/models."""
from __future__ import annotations

import re
import shutil
import time
from pathlib import Path


MAX_BYTES = 256 * 1024**2
MIN_FREE_BYTES = 1024**3
MAX_AGE_SECONDS = 7 * 86400


def prune(directory: Path, *, max_bytes=MAX_BYTES, min_free_bytes=MIN_FREE_BYTES,
          max_age_seconds=MAX_AGE_SECONDS, apply=False, protected=None):
    """Evict old canonical state-cache entries, oldest first; skip symlinks.

    The caller must pass the state-cache directory, never a project root.
    Only SHA1-named NPZ state entries are eligible. Temp files and non-cache filenames are excluded; named state-cache
    subdirectories share the same total budget.
    """
    directory=Path(directory)
    if max_bytes<0 or min_free_bytes<0 or max_age_seconds<0:
        raise ValueError('Cache budgets and retention age must be nonnegative.')
    if directory.is_symlink():raise ValueError('Refusing to prune a symlinked cache directory.')
    if not directory.exists():return dict(files=0,bytes=0,remaining_bytes=0)
    entries=[]
    for path in directory.rglob("*"):
        if (path.is_symlink() or not path.is_file() or
                re.fullmatch(r'[0-9a-f]{40}\.npz',path.name) is None):continue
        try:stat=path.stat()
        except FileNotFoundError:continue
        entries.append((stat.st_mtime,path,stat.st_size))
    total=sum(x[2] for x in entries);free=shutil.disk_usage(directory).free
    removed=0;count=0;now=time.time()
    for modified,path,size in sorted(entries):
        if protected is not None and path==Path(protected):continue
        if total<=max_bytes and free>=min_free_bytes and now-modified<=max_age_seconds:continue
        if apply:
            try:path.unlink()
            except FileNotFoundError:continue
        total-=size;free+=size;removed+=size;count+=1
    return dict(files=count,bytes=removed,remaining_bytes=total)
