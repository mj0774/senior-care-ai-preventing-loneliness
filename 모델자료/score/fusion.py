# score/fusion.py
# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Dict, Optional
import math

from .thresholds import Thresholds, band_of
from .lexicon import match_lexicon

# 가중치(기능 유지)
W_EMG, W_EMO, W_CTX, W_FEAT = 0.70, 1.10, 1.15, 0.60

NEG_EMOS = {"anxiety", "sadness", "anger", "disgust", "embarrassment"}
POS_EMOS = {"happiness", "neutral"}

def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, float(x)))

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

def _emo_score(senti: Optional[Dict[str, float]]) -> float:
    if not senti:
        return 0.0
    neg = sum(float(senti.get(k, 0.0) or 0.0) for k in NEG_EMOS)
    pos = sum(float(senti.get(k, 0.0) or 0.0) for k in POS_EMOS)
    return _clip(neg - 0.4 * pos, 0.0, 1.0)

def _ctx_score(night_norm: float, burst_norm: float, gap_norm: float) -> float:
    return _clip(0.55 * night_norm + 0.35 * burst_norm + 0.10 * gap_norm, 0.0, 1.0)

def _feat_quality(mean_length_norm: float) -> float:
    return _clip(mean_length_norm, 0.0, 1.0)

def _kw_signals(session_text: str):
    hits = match_lexicon(session_text or "")
    if not hits:
        return dict(has_any=False, has_core=False, has_med=False, has_viol=False, has_self=False)
    has_any = any(not h.get("negated") for h in hits)
    has_core = any((not h.get("negated")) and h.get("weight", 0) > 1.5 for h in hits)
    has_med = any((not h.get("negated")) and h.get("category") in ("medical", "call_emergency", "substance") for h in hits)
    has_viol = any((not h.get("negated")) and h.get("category") == "violence" for h in hits)
    has_self = any((not h.get("negated")) and h.get("category") in ("selfharm", "death_wish") for h in hits)
    return dict(has_any=has_any, has_core=has_core, has_med=has_med, has_viol=has_viol, has_self=has_self)

def fuse(
    *,
    emg_prob_cal: float,
    senti_probs: Optional[Dict[str, float]],
    derived_feats: Dict[str, float],
    session_text: str,
    n_utts: int = 0,
    evidence_text: Optional[str] = None,
    thresholds: Optional[Thresholds] = None,
    prev_neg_ctx: float = 0.0,
) -> Dict[str, float]:
    """응급확률/감정/맥락 특징을 융합해 risk(0~1)를 산출."""
    thr = thresholds or Thresholds()

    emg = _clip(emg_prob_cal)
    emo = _emo_score(senti_probs)
    ctx = _ctx_score(
        float(derived_feats.get("night_ratio_norm", 0.0) or 0.0),
        float(derived_feats.get("burst_ratio_norm", 0.0) or 0.0),
        float(derived_feats.get("gap_ratio_norm", 0.0) or 0.0),
    )
    feat = _feat_quality(float(derived_feats.get("mean_length_norm", 0.5) or 0.5))

    z = (
        W_EMG * (emg - 0.5)
        + W_EMO * (emo - 0.3)
        + W_CTX * (ctx - 0.3)
        + W_FEAT * (feat - 0.4)
    )
    base = _sigmoid(z)

    kw = _kw_signals(session_text)
    has_core, has_med = kw["has_core"], kw["has_med"]

    if senti_probs:
        happy = float(senti_probs.get("happiness", 0.0) or 0.0)
        neut = float(senti_probs.get("neutral", 0.0) or 0.0)
        if max(happy, neut) >= 0.80 and not (has_core or has_med):
            base *= 0.60

    clen = len((session_text or "").strip())
    if (clen < 25 or n_utts <= 1) and not has_core:
        base *= 0.75

    base = _clip(base + 0.06 * (prev_neg_ctx ** 0.7), 0.0, 1.0)

    if base >= thr.EMER_MIN and not (emg >= 0.98 and (has_core or has_med)):
        base = min(base, thr.CRIT_MAX - 1e-4)
    if base >= thr.CRIT_MIN and base < thr.EMER_MIN:
        if not (
            has_core
            or has_med
            or (derived_feats.get("night_ratio_norm", 0) >= 0.85 and derived_feats.get("burst_ratio_norm", 0) >= 0.85)
        ):
            base = min(base, thr.DANGER_MAX - 1e-4)
    if not (has_core or has_med):
        base *= 0.85

    risk = _clip(base, 0.0, 1.0)

    return {
        "risk": risk,
        "quality": feat,
        "contrib_emg": emg,
        "contrib_emo": emo,
        "contrib_ctx": ctx,
        "has_core_kw": has_core,
        "has_med_kw": has_med,
    }
