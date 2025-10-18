# score/actions.py
# -*- coding: utf-8 -*-
import re
from typing import List
from .lexicon import (
    get_emergency_lexicon,
    C_SELFHARM, C_DEATH,
    C_MEDICAL, C_SUBSTANCE,
    C_VIOLENCE, C_CALL,
    C_ISOLATION, C_FINANCE, C_COGNITIVE,
)

_LEXICON = get_emergency_lexicon()
_PAT = {cat: re.compile("|".join(pats), flags=re.IGNORECASE) for cat, pats in _LEXICON.items()}

def _match(text: str, cats: List[str]) -> bool:
    if not text:
        return False
    t = str(text)
    return any((_PAT.get(c) and _PAT[c].search(t)) for c in cats)

def recommend(grade, *, night_norm=0.0, burst_norm=0.0, gap_norm=0.0, session_text: str = "") -> List[str]:
    """등급+문맥(키워드)+야간/버스트 기반의 결정적(비랜덤) 대응안."""
    g = getattr(grade, "value", str(grade))
    is_night = (night_norm or 0.0) >= 0.55
    is_burst = (burst_norm or 0.0) >= 0.55

    has_med  = _match(session_text, [C_MEDICAL, C_SUBSTANCE])
    has_self = _match(session_text, [C_SELFHARM, C_DEATH])
    has_thrt = _match(session_text, [C_VIOLENCE])
    has_call = _match(session_text, [C_CALL])
    has_isol = _match(session_text, [C_ISOLATION])
    has_cog  = _match(session_text, [C_COGNITIVE])

    call_119 = has_med or has_self
    call_112 = has_thrt or (has_call and not call_119)

    acts: List[str] = []

    if g == "emergency":
        if call_119 and call_112:
            acts.append("즉시 112·119 동시 요청 및 위치/증상 정보 전달")
        elif call_119:
            acts.append("즉시 119 요청(호흡·의식·출혈/중독/자·타해 의심)")
        elif call_112:
            acts.append("즉시 112 요청(폭력/협박/범죄 위험)")
        else:
            acts.append("즉시 119 우선 요청 및 관제센터 동시 알림")
        acts.append("연속 콜/스피커폰 연결 시도 및 현재 상태 파악")
        acts.append("보호자·관제센터 동시 알림(현재 위치/상황 전파)")
        if is_night:
            acts.append("야간 취약 시간대 경고 및 10분 재확인 알림")
        return acts

    if g == "critical":
        if has_self:
            acts.append("보호자 1순위 즉시 연락, 무응답 시 112 상담 연결")
        if call_119:
            acts.append("증상 재확인 후 119 연결 권고")
        if call_112:
            acts.append("상황 경과 공유 후 112 상담 연결")
        if has_isol or has_cog:
            acts.append("지속 단절/인지 혼미 징후 모니터링 및 방문 점검 권고")
        acts.append("즉시 콜 시도 및 상태 확인(2회 이상)")
        if is_night or is_burst:
            acts.append("단시간 내 재발 주의 및 30분 재확인 알림")
        return acts

    if g == "danger":
        acts.append("보호자 연락 후 상태 확인 요청(말벗/안부 통화 유도)")
        if has_isol:
            acts.append("단절 징후 지속 시 주간 방문 케어 연계 검토")
        if has_cog:
            acts.append("인지 혼미/길잃음 징후 확인 및 동선/복약 체크")
        if is_night:
            acts.append("야간 취약 시간대 안내 및 수면/복약 체크 권고")
        if is_burst:
            acts.append("짧은 간격 반복 발화 모니터링 강화")
        return acts

    acts.append("정상 모니터링 유지")
    if is_burst or is_night:
        acts.append("취약 패턴(야간/버스트) 누적 감시")
    return acts
