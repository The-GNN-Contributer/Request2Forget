from __future__ import annotations

import copy
import importlib.metadata
import json
import platform
import tempfile
import traceback
from pathlib import Path

from .common import atomic_json, file_hash, file_lock, read_json, root


PACKAGES = (
    'torch', 'torch-geometric', 'numpy', 'pandas', 'scikit-learn',
    'transformers', 'accelerate', 'sentence-transformers',
    'rank-bm25', 'bitsandbytes', 'huggingface-hub', 'filelock',
)


def runtime_fingerprint() -> dict:
    """Stable installed-runtime details; excludes changing free memory and paths."""
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    import torch
    return {
        'python': platform.python_version(),
        'os': platform.system(),
        'os_release': platform.release(),
        'machine': platform.machine(),
        'packages': versions,
        'torch_cuda': torch.version.cuda,
        'active_gpu': torch.cuda.get_device_name(torch.cuda.current_device()) if torch.cuda.is_available() else None,
    }


def check_runtime(cfg: dict) -> dict:
    """Run small real kernels instead of inferring compatibility from imports."""
    import torch
    results = []

    def probe(name, fn):
        try:
            details = fn()
            results.append({'name': name, 'status': 'passed', 'details': details})
        except Exception as exc:
            results.append({'name': name, 'status': 'failed',
                            'error': repr(exc), 'traceback': traceback.format_exc()})

    device = torch.device(cfg['device'])

    def locking():
        from filelock import FileLock, Timeout
        with tempfile.TemporaryDirectory(prefix='request2forget runtime ') as directory:
            path = Path(directory) / 'UTF8_caf\u00e9.json'
            lockpath = str(path) + '.lock'
            with file_lock(lockpath):
                atomic_json(path, {'text': 'Caf\u00e9 / \uc11c\uc6b8', 'path': r'C:\Data\reviews'})
                assert read_json(path)['text'] == 'Caf\u00e9 / \uc11c\uc6b8'
                other = FileLock(lockpath)
                try:
                    other.acquire(timeout=0.15)
                except Timeout:
                    pass
                else:
                    other.release()
                    raise AssertionError('Concurrent exclusive lock was incorrectly granted')
            with file_lock(lockpath, timeout=1):
                pass
        return 'UTF-8 I/O, exclusive lock and release verified'

    def cuda_ops():
        if device.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for this runtime profile; no CPU fallback.')
        info = torch.cuda.get_device_properties(device)
        version = tuple(int(x) for x in (torch.version.cuda or '0.0').split('.')[:2])
        if info.major >= 10 and version < (12, 8):
            raise RuntimeError('This GPU needs the cu128 profile rather than the older cu124 profile. Create a fresh environment with -Profile cu128.')
        a = torch.randn(32, 32, device=device, requires_grad=True)
        loss = (a @ a.T).square().mean()
        loss.backward()
        torch.cuda.synchronize(device)
        if not torch.isfinite(loss) or not torch.isfinite(a.grad).all():
            raise RuntimeError('Non-finite CUDA probe result')
        return {'gpu': info.name, 'capability': [info.major, info.minor],
                'total_vram_gib': round(info.total_memory / 2**30, 2),
                'compiled_arches': torch.cuda.get_arch_list()}

    def graph_ops():
        from torch_geometric.nn import GCNConv, GATConv
        x = torch.randn(4, 8, device=device)
        edges = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], device=device)
        for constructor in (GCNConv, GATConv):
            layer = constructor(8, 4).to(device)
            y = layer(x, edges)
            y.square().mean().backward()
            if not torch.isfinite(y).all():
                raise RuntimeError('Non-finite graph layer output')
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        return 'GCNConv and GATConv forward/backward'

    def quantization_ops():
        if cfg.get('llm', {}).get('quantization') != '4bit':
            return '4-bit quantization not selected'
        import bitsandbytes as bnb
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        layer = bnb.nn.Linear4bit(64, 32, bias=False, compute_dtype=dtype,
                                 quant_type='nf4').to(device)
        with torch.no_grad():
            y = layer(torch.randn(2, 64, device=device, dtype=dtype))
        if not torch.isfinite(y).all():
            raise RuntimeError('Non-finite 4-bit layer output')
        torch.cuda.synchronize(device)
        return {'compute_dtype': str(dtype), 'shape': list(y.shape)}

    probe('file_lock_and_utf8', locking)
    probe('cuda_forward_backward', cuda_ops)
    if results[-1]['status'] == 'passed':
        probe('pyg_forward_backward', graph_ops)
        probe('bitsandbytes_nf4', quantization_ops)
    else:
        results.extend({'name': name, 'status': 'not_run', 'reason': 'CUDA probe failed'}
                       for name in ['pyg_forward_backward', 'bitsandbytes_nf4'])
    report = {'runtime': runtime_fingerprint(), 'checks': results,
              'note': 'Interface/kernel probes only, not full LLM loading or scientific validation.'}
    atomic_json(root(cfg, 'preflight', 'runtime_results.json'), report)
    print(json.dumps(report, indent=2))
    if any(row['status'] != 'passed' for row in results):
        raise RuntimeError('Runtime preflight failed; inspect preflight/runtime_results.json before running experiments.')
    return report


def verify_llms(cfg: dict) -> dict:
    """Download/load each locked model and actually generate a small response."""
    from .llm import LocalLLM
    test = copy.deepcopy(cfg)
    test['run_dir'] = str(root(cfg, 'preflight', 'llm_probe'))
    test['llm']['max_new_tokens'] = 64
    results = []
    for alias in cfg['models']:
        client = None
        try:
            client = LocalLLM(test, alias)
            client.load()
            response = client.call(
                [{'role': 'user', 'content': 'Reply with the single word READY.'}],
                role='interpretation', seed=1234)
            if not response.strip():
                raise RuntimeError('Empty LLM probe response')
            results.append({'model': alias, 'status': 'passed',
                            'response': response, 'revision': client.lock})
        except Exception as exc:
            results.append({'model': alias, 'status': 'failed', 'error': repr(exc),
                            'traceback': traceback.format_exc()})
        finally:
            if client is not None:
                client.close()
    report = {'runtime': runtime_fingerprint(), 'results': results,
              'model_lock_hash': file_hash(Path(cfg['upstream_dir']) / 'models.lock.json'),
              'note': 'Short loading/inference probe; does not establish full-context VRAM feasibility or answer quality.'}
    atomic_json(root(cfg, 'preflight', 'llm_results.json'), report)
    print(json.dumps(report, indent=2))
    if not results or any(row['status'] != 'passed' for row in results):
        raise RuntimeError('LLM preflight failed. Inspect preflight/llm_results.json; no CPU/model substitution was made.')
    return report
