from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .dataset import load_channel
from .features import time_features, window_signal
from .models import (
    CwruDiagnosisOutput,
    DiagnosisResult,
    DemoConfig,
    FeatureSummary,
    FaultLabel,
    SignalRef,
    TrainEvalReport,
)


@dataclass
class FeatureBatch:
    X: np.ndarray  # (N, F)
    y: np.ndarray  # (N,)
    label_hist: Dict[str, int]


class FeatureAgent:
    name = "feature_agent"

    def run(self, samples: List[SignalRef], cfg: DemoConfig) -> FeatureBatch:
        X_list = []
        y_list = []
        hist: Dict[str, int] = {}

        for s in samples:
            sig = load_channel(s.file_path, s.channel)
            wins = window_signal(sig, cfg.window.window_size, cfg.window.stride, cfg.window.max_windows_per_file)
            if wins.size == 0:
                continue
            feats = np.stack([time_features(w) for w in wins], axis=0)
            X_list.append(feats)
            y_list.append(np.full((feats.shape[0],), s.label.value, dtype=object))
            hist[s.label.value] = hist.get(s.label.value, 0) + feats.shape[0]

        if not X_list:
            raise RuntimeError("No windows extracted. Try smaller window_size or different rpm.")

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)
        return FeatureBatch(X=X, y=y, label_hist=hist)


class DiagnoseAgent:
    name = "diagnose_agent"

    def run(self, batch: FeatureBatch, cfg: DemoConfig) -> CwruDiagnosisOutput:
        X, y = batch.X, batch.y
        labels = [FaultLabel.normal.value, FaultLabel.ir.value, FaultLabel.or_.value, FaultLabel.ball.value]

        # 检测样本数，若某类别<2样本则禁用 stratify（参考 demo 程序健壮性）
        _, counts = np.unique(y, return_counts=True)
        stratify = y if counts.min() >= 2 else None
        if stratify is None:
            print("[WARN] Some classes have <2 samples; stratify disabled for train_test_split")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=cfg.test_size, random_state=cfg.random_seed, stratify=stratify
        )

        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel=cfg.svm.kernel, C=cfg.svm.C, gamma=cfg.svm.gamma, probability=True))
        ])
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
        cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()
        report_txt = classification_report(y_test, y_pred, labels=labels)

        # 单样本推理展示
        proba = clf.predict_proba(X_test[:1])[0]
        classes = clf.named_steps["svm"].classes_
        probs = {str(c): float(p) for c, p in zip(classes, proba)}
        best_label, best_p = max(probs.items(), key=lambda kv: kv[1])

        output = CwruDiagnosisOutput(
            feature_summary=FeatureSummary(
                n_samples=int(X.shape[0]),
                n_features=int(X.shape[1]),
                label_hist=batch.label_hist,
            ),
            eval_report=TrainEvalReport(
                accuracy=acc,
                macro_f1=macro_f1,
                labels=labels,
                confusion_matrix=cm,
                classification_report=report_txt,
            ),
            one_result=DiagnosisResult(
                label=FaultLabel(best_label),
                confidence=float(best_p),
                probs=probs,
            ),
        )
        return output
