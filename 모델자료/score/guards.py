# score/guards.py
from __future__ import annotations
from typing import Dict, Optional, Tuple
from .lexicon import any_danger_keyword


def should_dispatch(
    *,
    risk_score: float,
    emg_soft: float,
    senti_probs: Optional[Dict[str, float]] = None,
    night_norm: Optional[float] = None,
    burst_norm: Optional[float] = None,
    evidence_text: Optional[str] = None,
    session_text: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    즉시 출동(112/119) 트리거 여부를 규칙적으로 판정.
    반환: (triggered, rule_tag)
    """
    txt = (evidence_text or "") + " " + (session_text or "")
    kw_ok, kw_score, _ = any_danger_keyword(txt)

    behavior_ok = ((night_norm or 0.0) >= 0.5) or ((burst_norm or 0.0) >= 0.5)

    ok = (
        (kw_ok and risk_score >= 0.95 and emg_soft >= 0.98 and behavior_ok)
        or (kw_ok and kw_score >= 1.2 and risk_score >= 0.99)
    )

    return bool(ok), ("dispatch_rule=KW&A" if ok else "dispatch_rule=none")
