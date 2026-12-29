"""CPU timings for trained window predictors, with explicitly separated scopes."""
from __future__ import annotations

import resource
import sys
from time import perf_counter_ns

import numpy as np
import torch


def benchmark_window_predictor(model, windows, t_obs, *, warmup=10, repeats=100):
    """Time public single-window inference and network-only batches of 1 and 32.

    Process peak RSS includes Python/Torch imports, checkpoint loading and
    all benchmark calls. It is not incremental tensor memory. Run each model
    in a fresh process, with the same thread count and machine.
    """
    if repeats < 1 or warmup < 0 or len(windows) < 1:
        raise ValueError('Need windows, positive repeats and nonnegative warmup.')
    if model.device != 'cpu':
        raise ValueError('This benchmark measures CPU inference only.')
    net = model.net.eval()

    def measure(call):
        for _ in range(warmup):
            call()
        values = []
        for _ in range(repeats):
            start = perf_counter_ns(); call()
            values.append((perf_counter_ns() - start) / 1e6)
        return dict(median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)))

    with torch.inference_mode():
        result = dict(end_to_end_batch1=measure(lambda: model.predict(windows[0], float(t_obs[0]), 1.)))
        for batch in (1, 32):
            indices = np.arange(batch) % len(windows)
            x = torch.tensor(model.feature_scaler.apply(windows[indices]), dtype=torch.float32)
            result[f'network_batch{batch}'] = measure(lambda: net(x))
    result.update(
        parameters=sum(p.numel() for p in net.parameters()),
        regression_path_parameters=sum(p.numel() for name, p in net.named_parameters()
                                       if not name.startswith('risk_head.')),
        parameter_bytes=sum(p.numel() * p.element_size() for p in net.parameters()),
        buffer_bytes=sum(b.numel() * b.element_size() for b in net.buffers()),
        process_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                              * (1 if sys.platform == 'darwin' else 1024),
        device='cpu', torch_threads=torch.get_num_threads(), warmup=warmup, repeats=repeats,
        window_shape=list(windows.shape[1:]))
    return result
