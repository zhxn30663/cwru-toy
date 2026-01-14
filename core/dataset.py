from __future__ import annotations

import io
import os
import re
import zipfile
from typing import List, Optional

import numpy as np
import requests

from .models import FaultLabel, SignalRef

REPO_ZIP_URL = "https://github.com/srigas/CWRU_Bearing_NumPy/archive/refs/heads/main.zip"


def ensure_dataset(cache_dir: str = "./cwru_npz_cache") -> str:
    """
    Download & extract repo zip if not exists.
    Returns extracted repo root path.
    """
    os.makedirs(cache_dir, exist_ok=True)
    extracted_root = os.path.join(cache_dir, "CWRU_Bearing_NumPy-main")
    marker = os.path.join(cache_dir, ".extracted_ok")

    if os.path.exists(marker) and os.path.isdir(extracted_root):
        return extracted_root

    r = requests.get(REPO_ZIP_URL, timeout=180)
    r.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        zf.extractall(cache_dir)

    with open(marker, "w", encoding="utf-8") as f:
        f.write("ok")

    return extracted_root


def discover_npz_files(repo_root: str, rpm: int) -> List[str]:
    data_dir = os.path.join(repo_root, "Data")
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data dir not found: {data_dir}")

    # CWRU 数据在 "Data/{rpm} RPM/" 子目录下
    rpm_dir = os.path.join(data_dir, f"{rpm} RPM")
    if not os.path.isdir(rpm_dir):
        raise FileNotFoundError(f"RPM dir not found: {rpm_dir}. Available: {os.listdir(data_dir) if os.path.isdir(data_dir) else 'N/A'}")

    files = []
    for fn in os.listdir(rpm_dir):
        if fn.endswith(".npz") and fn.startswith(f"{rpm}_"):
            files.append(os.path.join(rpm_dir, fn))
    return sorted(files)


def label_from_filename(path: str) -> Optional[FaultLabel]:
    name = os.path.basename(path)

    if "_Normal" in name:
        return FaultLabel.normal
    if "_IR_" in name:
        return FaultLabel.ir
    if "_OR@" in name or "_OR_" in name:
        return FaultLabel.or_
    # ball rolling element
    if re.search(r"(^|_)B(_|@)", name) or "_B_" in name:
        return FaultLabel.ball

    return None


def pick_samples(files: List[str], wanted: List[FaultLabel]) -> List[SignalRef]:
    out: List[SignalRef] = []
    for fp in files:
        lab = label_from_filename(fp)
        if lab is None or lab not in wanted:
            continue
        rpm = int(os.path.basename(fp).split("_", 1)[0])
        out.append(SignalRef(file_path=fp, channel="DE", rpm=rpm, label=lab))
    return out


def load_channel(npz_path: str, channel: str) -> np.ndarray:
    data = np.load(npz_path)
    if channel not in data.files:
        channel = data.files[0]
    x = data[channel]
    # 对于 2D 数组，flatten 而不是只取第一行
    return np.asarray(x).reshape(-1)
