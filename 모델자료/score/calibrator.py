# score/calibrator.py
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LogisticRegression

@dataclass
class CalibratorConfig:
    C: float = 1.0
    max_iter: int = 100

class ScoreCalibrator:
    def __init__(self, cfg: CalibratorConfig):
        self.cfg = cfg
        self.emg_model = None

    def fit_emergency(self, raw_scores: np.ndarray, labels: np.ndarray):
        X = np.asarray(raw_scores, dtype=float).reshape(-1, 1)
        y = np.asarray(labels, dtype=int)
        lr = LogisticRegression(C=self.cfg.C, max_iter=self.cfg.max_iter)
        lr.fit(X, y)
        self.emg_model = lr

    def apply_emergency(self, x: float) -> float:
        if self.emg_model is None:
            return float(x)
        p = self.emg_model.predict_proba(np.array([[float(x)]], dtype=float))[0, 1]
        return float(p)
