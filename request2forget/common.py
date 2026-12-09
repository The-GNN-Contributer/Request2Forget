from __future__ import annotations
import contextlib
import dataclasses
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Iterable
import numpy as np
import yaml


def digest(value: Any, n: int = 32) -> str:
    if isinstance(value, bytes):
        data = value
    else:
        data = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    return hashlib.sha256(data).hexdigest()[:n]


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'w', encoding='utf8') as f:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False, default=str)
            f.write('\n')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def read_json(path: str | Path) -> Any:
    with open(path, encoding='utf8') as f: return json.load(f)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'w', encoding='utf8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False, default=str) + '\n')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def ordered(values, seed: int):
    return sorted(values, key=lambda v: digest([seed, v]))


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        # Scatter kernels may be non-deterministic on CUDA; recorded in the run manifest.
    except ImportError: pass


def _expand_environment(value):
    # Parse YAML before expanding: C:\Users\... must not become a YAML escape.
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [_expand_environment(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_environment(v) for k, v in value.items()}
    return value


def load_config(path: str | Path) -> dict:
    # Accept the UTF-8 BOM written by Windows PowerShell 5.1 editors.
    with open(path, encoding='utf-8-sig') as f:
        cfg = _expand_environment(yaml.safe_load(f))
    if not isinstance(cfg, dict):
        raise ValueError('Configuration must be a YAML mapping.')
    cfg['_config_file'] = str(Path(path).resolve())
    cfg['run_dir'] = str(Path(cfg['run_dir']).resolve())
    cfg['upstream_dir'] = str(Path(cfg.get('upstream_dir', 'upstream')).resolve())
    if cfg.get('paper_mode') and cfg['device'] == 'cpu':
        pass
    return cfg


def root(cfg: dict, *parts: str) -> Path:
    return Path(cfg['run_dir']).joinpath(*parts)


def freeze_run(cfg: dict) -> None:
    root(cfg).mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in cfg.items() if k != '_config_file'}
    manifest = root(cfg, 'config.lock.json')
    if manifest.exists() and read_json(manifest) != clean:
        raise RuntimeError('Configuration differs from this run. Use a NEW run_dir; do not overwrite held-out results.')
    if not manifest.exists(): atomic_json(manifest, clean)
    code_dir = Path(__file__).parent
    code = {p.name: file_hash(p) for p in code_dir.glob('*.py')}
    lock = root(cfg, 'code.lock.json')
    if lock.exists() and read_json(lock) != code:
        raise RuntimeError('Implementation changed after run creation. Start a new run_dir.')
    if not lock.exists(): atomic_json(lock, code)


def require_gpu(device: str) -> None:
    import torch
    if str(device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but torch.cuda.is_available() is false. Install the GPU environment; no silent CPU fallback.')


@contextlib.contextmanager
def file_lock(path: str | Path, timeout: float = -1):
    """Process lock using OS-backed locking on Windows and POSIX.

    The default waits for long GPU jobs rather than expiring after seconds.
    The lock is released if a process exits. Do not use network/cloud-synced
    directories for mutable experiment state.
    """
    from filelock import FileLock
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(p), timeout=timeout):
        yield


def safe_float(x) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


def batched(seq, n):
    for i in range(0, len(seq), n): yield seq[i:i+n]
