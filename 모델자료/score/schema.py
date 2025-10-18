# score/schema.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum


# -----------------------------
# 0) 등급 정의
# -----------------------------
class RiskGrade(str, Enum):
    positive = "positive"
    danger = "danger"
    critical = "critical"
    emergency = "emergency"


# -----------------------------
# 1) 입력 스키마
# -----------------------------
@dataclass
class WindowMeta:
    session_id: Optional[str] = None
    window_id: Optional[str] = None
    start_ts: Optional[str] = None   # ISO8601 문자열 권장
    end_ts: Optional[str] = None
    n_utts: Optional[int] = None     # 창 내 발화 개수
    doll_id: Optional[str] = None    # 기기/이용자 식별자(가능하면 익명화 ID)


@dataclass
class EmergencyOutput:
    """응급 이진 모델 결과"""
    label: int                 # 0 or 1
    prob: float                # [0,1] 예측 확률/스코어
    evidence_text: Optional[str] = None  # 모델이 뽑은 근거 문장(있다면)


@dataclass
class SentimentOutput:
    """감성 7클래스 모델 결과"""
    label: str                       # 예: "anger" 등
    probs: Dict[str, float]          # 각 라벨별 확률, 합계≈1.0
    evidence_text: Optional[str] = None


@dataclass
class DerivedZ:
    """파생 변수(z-score들). 모두 표준화 값(대체로 -3~+3 범위)"""
    mean_length: float = 0.0
    std_length: float = 0.0
    mean_gap_sec: float = 0.0
    max_gap_sec: float = 0.0
    min_gap_sec: float = 0.0
    night_ratio: float = 0.0
    burst_ratio: float = 0.0
    gap_ratio: float = 0.0
    # 필요한 게 더 생기면 여기에 계속 추가


@dataclass
class WindowInput:
    """스코어링 엔진의 단일 입력 단위(윈도우)"""
    utt_texts: List[str]                 # 창 내 원문 발화들(정규화 후 텍스트 권장)
    emergency: EmergencyOutput           # 응급 이진 결과
    sentiment: SentimentOutput           # 감성 7클래스 결과
    derived: DerivedZ                    # 파생 z-score들
    meta: Optional[WindowMeta] = None    # 메타 정보(선택)


# -----------------------------
# 2) 내부 중간 정보(기여도/근거)
# -----------------------------
@dataclass
class FeatureContrib:
    """최종 위험도에 대한 각 요소별 기여도(해석/디버깅용)"""
    emg: float = 0.0
    neg_affect: float = 0.0
    burst: float = 0.0
    night: float = 0.0
    gap_spike: float = 0.0
    others: Dict[str, float] = field(default_factory=dict)  # 확장 슬롯


@dataclass
class EvidenceSpan:
    """근거 스팬(짧은 구절)"""
    text: str
    source: str                 # "emergency_model" | "sentiment_model" | "rule" 등
    score: Optional[float] = None


@dataclass
class EvidencePack:
    """근거 묶음 + 요약"""
    spans: List[EvidenceSpan] = field(default_factory=list)
    summary: Optional[str] = None


# -----------------------------
# 3) 출력 스키마
# -----------------------------
@dataclass
class RiskResult:
    grade: RiskGrade                # 최종 등급
    confidence: float               # [0,1], 등급 신뢰도
    risk_score: float               # [0,1], 연속 위험 점수
    contrib: FeatureContrib         # 요소별 기여도(설명가능성)
    evidence: EvidencePack          # 근거(스팬 + 1~2문장 요약)
    actions: List[str]              # 권장 대처 방안 텍스트 리스트
    meta: Optional[WindowMeta] = None


# -----------------------------
# 4) 상태(temporal smoothing용)
# -----------------------------
@dataclass
class TemporalState:
    """이전 창의 상태(감성/응급 평활, 이전 등급 등)"""
    prev_grade: RiskGrade = RiskGrade.positive
    senti_ema: Dict[str, float] = field(default_factory=dict)  # 감성 확률의 EMA
    emg_ema: Optional[float] = None                            # 응급 확률 EMA


# -----------------------------
# 5) 간단한 유효성 검사 도우미
# -----------------------------
def validate_window_input(x: WindowInput) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not x.utt_texts or not isinstance(x.utt_texts, list):
        errors.append("utt_texts는 비어있지 않은 리스트여야 합니다.")
    if not (0.0 <= x.emergency.prob <= 1.0):
        errors.append("emergency.prob는 [0,1] 범위여야 합니다.")
    if x.emergency.label not in (0, 1):
        errors.append("emergency.label은 0 또는 1이어야 합니다.")
    p_sum = sum(x.sentiment.probs.values()) if x.sentiment.probs else 0.0
    if not (0.9 <= p_sum <= 1.1):  # float 오차 허용
        errors.append("sentiment.probs의 합은 ≈1.0이어야 합니다.")
    return (len(errors) == 0, errors)
