# score/display.py
# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Dict, Optional
from .thresholds import Thresholds, band_of
from .lexicon import match_lexicon

def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))

def _distance_from_band(r: float, thr: Thresholds) -> float:
    b = band_of(r, thr)
    if b == "positive":
        lo, hi = 0.0, thr.POS_MAX
    elif b == "danger":
        lo, hi = thr.DANGER_MIN, thr.DANGER_MAX
    elif b == "critical":
        lo, hi = thr.CRIT_MIN, thr.CRIT_MAX
    else:
        lo, hi = thr.EMER_MIN, 1.0
    mid = (lo + hi) / 2.0
    half = max(1e-6, (hi - lo) / 2.0)
    return _clip(1.0 - abs(r - mid) / half, 0.0, 1.0)

def _entropy_strength(senti_probs: Optional[Dict[str, float]]) -> float:
    if not senti_probs:
        return 0.0
    pmax = max(0.0, max(float(v) for v in senti_probs.values()))
    base = 1.0 / 7.0
    if pmax <= base:
        return 0.0
    return _clip((pmax - base) / (1.0 - base), 0.0, 1.0)

def _has_core_kw(text: str) -> bool:
    hits = match_lexicon(text or "")
    return any(h for h in hits if (h.get("negated") is False) and h.get("weight", 0) > 1.5)

def _text_quality(session_text: str, n_utts: int, meanlen_norm: float, lex_core: Optional[bool]) -> float:
    s = (session_text or "").strip()
    clen = len(s)
    if clen <= 10:   len_score = 0.05
    elif clen <= 25: len_score = 0.20
    elif clen <= 60: len_score = 0.45
    elif clen <= 120: len_score = 0.70
    elif clen <= 200: len_score = 0.85
    else: len_score = 1.0

    if n_utts <= 0: turn_score = 0.0
    elif n_utts == 1: turn_score = 0.20
    elif n_utts == 2: turn_score = 0.35
    elif n_utts <= 4: turn_score = 0.55
    elif n_utts <= 7: turn_score = 0.75
    else: turn_score = 1.0

    meanlen_score = 0.3 + 0.6 * _clip(meanlen_norm, 0.0, 1.0)

    short_penalty = 0.0
    if clen < 25 or n_utts <= 1:
        short_penalty = 0.30
        if lex_core:
            short_penalty *= 0.35

    qual = 0.40 * len_score + 0.35 * turn_score + 0.25 * meanlen_score
    return _clip(qual - short_penalty, 0.0, 1.0)

def make_confidence(
    *,
    risk_adj: float,
    emg_soft: float = 0.0,
    quality: Optional[float] = None,
    senti_probs: Optional[Dict[str, float]] = None,
    thresholds: Optional[Thresholds] = None,
    n_utts: int = 0,
    meanlen_norm: float = 0.5,
    session_text: str = "",
    prev_neg_ctx: float = 0.0,
    risk_grade: Optional[str] = None,
    lex_core: Optional[bool] = None,
    **_
) -> int:
    thr = thresholds or Thresholds()
    r = _clip(risk_adj, 0.0, 1.0)
    if lex_core is None:
        lex_core = _has_core_kw(session_text)

    band_conf = _distance_from_band(r, thr)
    emo_conf  = _entropy_strength(senti_probs)

    qual = _text_quality(session_text, n_utts, meanlen_norm, lex_core) if quality is None else _clip(quality, 0.0, 1.0)

    # 가중 합(보수적)
    w_band, w_emo, w_text = 0.30, 0.30, 0.40
    base = (w_band * band_conf + w_emo * emo_conf + w_text * qual)

    # 소폭 보정
    adj = 0.10 * abs(_clip(emg_soft, 0.0, 1.0) - 0.5) * 2.0 + 0.08 * (_clip(prev_neg_ctx, 0, 1) ** 0.7)
    conf = _clip((base + adj) * 100.0, 0.0, 100.0)

    # 코어 키워드 없이 높은 밴드 → 상한
    b = band_of(r, thr)
    if not lex_core and b in ("critical", "emergency"):
        conf = min(conf, 65.0)

    # 결정론적 소폭 다양화
    clen = len((session_text or "").strip())
    if clen >= 180: conf += 1.5
    elif clen >= 120: conf += 0.8
    elif clen <= 15: conf -= 2.0
    elif clen <= 30: conf -= 1.0

    return int(round(_clip(conf, 5.0, 92.0)))
