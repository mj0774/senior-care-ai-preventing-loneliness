# score/thresholds.py
# -*- coding: utf-8 -*-
from dataclasses import dataclass

@dataclass
class Thresholds:
    # 밴드 경계(0~1) — 상향 조정: danger/critical/emergency가 더 어렵게
    POS_MAX:   float = 0.28  
    DANGER_MIN: float = 0.28
    DANGER_MAX: float = 0.55 
    CRIT_MIN:   float = 0.55
    CRIT_MAX:   float = 0.78 
    EMER_MIN:   float = 0.78 

def band_of(r: float, t: Thresholds) -> str:
    if r < t.DANGER_MIN:
        return "positive"
    if r < t.DANGER_MAX:
        return "danger"
    if r < t.CRIT_MAX:
        return "critical"
    return "emergency"

def to_grade(r: float, cfg: Thresholds) -> str:
    return band_of(float(r), cfg)
