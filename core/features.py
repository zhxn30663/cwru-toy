from __future__ import annotations

import numpy as np
from scipy import stats


def window_signal(x: np.ndarray, win: int, stride: int, max_windows: int) -> np.ndarray:
    x = np.asarray(x).reshape(-1)
    n = x.size
    if n == 0:
        return np.empty((0, win), dtype=float)
    
    # 若信号较短，自动收缩窗口（参考 demo 程序的健壮性）
    win = min(win, n)
    stride = max(1, stride)

    idx = np.arange(0, n - win + 1, stride)
    if idx.size == 0:
        return np.empty((0, win), dtype=float)
    if idx.size > max_windows:
        idx = idx[:max_windows]

    return np.stack([x[i:i + win] for i in idx], axis=0)


def time_features(w: np.ndarray) -> np.ndarray:
    w = w.astype(float)
    eps = 1e-12

    mean = w.mean()
    std = w.std(ddof=0) + eps
    rms = np.sqrt(np.mean(w ** 2)) + eps
    peak = np.max(np.abs(w)) + eps
    crest = peak / rms
    kurt = stats.kurtosis(w, fisher=True, bias=False)  # excess kurtosis
    skew = stats.skew(w, bias=False)
    p2p = w.max() - w.min()
    mad = np.mean(np.abs(w - mean)) + eps
    shape = rms / (np.mean(np.abs(w)) + eps)
    impulse = peak / (np.mean(np.abs(w)) + eps)

    feats = np.array([mean, std, rms, peak, crest, kurt, skew, p2p, mad, shape, impulse], dtype=float)
    # 防止恒定信号导致的 NaN/Inf 进入后续流程
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
