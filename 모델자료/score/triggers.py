# score/triggers.py
from __future__ import annotations
from typing import Optional, Dict, Any, List
from .lexicon import any_danger_keyword, is_benign_context

def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x

def _neg_cluster(s: Optional[Dict[str,float]]) -> float:
    if not isinstance(s, dict): return 0.0
    return float(s.get("anxiety",0.0))+float(s.get("sadness",0.0))+ \
           float(s.get("anger",0.0))+float(s.get("disgust",0.0))

def _pos_cluster(s: Optional[Dict[str,float]]) -> float:
    if not isinstance(s, dict): return 0.0
    return float(s.get("neutral",0.0))+float(s.get("happiness",0.0))

def apply_triggers(
    *,
    risk: float,
    senti_probs: Optional[Dict[str, float]] = None,
    night_norm: Optional[float] = None,
    burst_norm: Optional[float] = None,
    gap_norm: Optional[float] = None,
    meanlen_norm: Optional[float] = None,
    n_utts: Optional[int] = None,
    evidence_text: Optional[str] = None,
    session_text: Optional[str] = None,
) -> Dict[str, Any]:

    mods: List[str] = []
    cap = None
    r = float(risk)
    quality = 1.0

    txt = (evidence_text or "") + " " + (session_text or "")
    negc = max(0.0, min(1.0, _neg_cluster(senti_probs)))
    posc = max(0.0, min(1.0, _pos_cluster(senti_probs)))

    # 1) 감정 우선 상한 (더 보수화)
    if negc < 0.50 and r > 0.49:
        r = 0.49; cap = "cap@0.49(neg<0.50)"; mods.append("s-gate:verylow")
    elif negc < 0.70 and r > 0.65:
        r = 0.65; cap = (cap or "") + ";cap@0.65(neg<0.70)"; mods.append("s-gate:low")
    elif negc < 0.90 and r > 0.80:
        r = 0.80; cap = (cap or "") + ";cap@0.80(neg<0.90)"; mods.append("s-gate:mid")

    # 2) 키워드
    kw_ok, kw_score, kw_tags = any_danger_keyword(txt)
    if kw_ok:
        boost = min(0.12, 0.04 + 0.06*negc + 0.02*kw_score)
        r = min(1.0, r + boost)
        mods.append("kw+" + "|".join(kw_tags[:3]))
    else:
        if r > 0.70:
            r = 0.70; cap = (cap or "") + ";cap@0.70(no_kw)"; mods.append("kw-cap")

    # 3) 행태 신호
    behavior_ok = ((night_norm or 0.0) >= 0.50) or ((burst_norm or 0.0) >= 0.50) or ((gap_norm or 0.0) >= 0.55)
    if not behavior_ok and r > 0.75:
        r = 0.75; cap = (cap or "") + ";cap@0.75(no_behavior)"; mods.append("beh-cap")

    # 4) 초단문/발화수 적음 → 위험도/품질 하향
    if (meanlen_norm is not None and meanlen_norm < 0.2) or (n_utts is not None and n_utts <= 2):
        r *= 0.90
        quality *= 0.80
        mods.append("short_or_few")

    # 5) 긍정/중립 우세 & 키워드/행태도 약하면 강한 하향
    if (posc >= 0.60) and (not kw_ok) and (not behavior_ok):
        r *= 0.70
        if r > 0.45: r = 0.45
        cap = (cap or "") + ";cap@0.45(pos_dom)"
        quality *= 0.95
        mods.append("pos-dominant")

    # 6) 안심 문맥
    if is_benign_context(txt):
        r *= 0.75
        if r > 0.45: r = 0.45
        cap = (cap or "") + ";cap@0.45(benign)"
        quality *= 0.90
        mods.append("benign-strong")

    # 7) 최종 안전장치: 키워드/행태 모두 없으면 danger 이상 금지
    if (not kw_ok) and (not behavior_ok) and r >= 0.60:
        r = 0.59
        cap = (cap or "") + ";cap@0.59(no_kw_no_behavior)"
        mods.append("guard:no-promo")

    return {"risk_adj": _clip01(r), "mods": mods, "cap": cap, "quality": max(0.0, min(1.0, quality))}
