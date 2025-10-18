# -*- coding: utf-8 -*-
import re
from dataclasses import dataclass, field
from typing import List, Optional, Pattern, Dict, Any

C_SELFHARM = "selfharm"
C_DEATH = "death_wish"
C_MEDICAL = "medical"
C_CALL = "call_emergency"
C_VIOLENCE = "violence"
C_ISOLATION = "isolation"
C_FINANCE = "finance_crisis"
C_COGNITIVE = "cognitive"
C_META = "meta"
C_SUBSTANCE = "substance"
C_MISC = "misc_risk"

S_INFO = "info"
S_CAUTION = "caution"
S_RISK = "risk"
S_ACUTE = "acute"
S_EMER = "emergency"

NEGATION_DEFAULT = r"(농담|장난|드립|예시|가사|노래|뉴스|기사|연습|시험|그런 말.*하지 마|그런 말.*아니|그런 생각.*안[했해]|아닌 말|아니야|아녜요|아니라고)"

RX_FLAGS = re.IGNORECASE
def _rx(p: str) -> Pattern: return re.compile(p, RX_FLAGS)
def _flex(s: str) -> str: return s.replace(" ", r"\s*")

@dataclass
class LexEntry:
    pattern: str
    category: str
    severity: str
    weight: float = 1.0
    near_scope: int = 12
    negation: Optional[str] = None
    compiled: Pattern = field(init=False, repr=False)
    def __post_init__(self): self.compiled = _rx(self.pattern)
    def neg_rx(self) -> Optional[Pattern]:
        pat = self.negation if self.negation is not None else NEGATION_DEFAULT
        return _rx(pat) if pat else None

LEX: List[LexEntry] = []

# 자/타해·죽음 의사
for p in [
    r"죽\s*고\s*싶", r"죽\s*을까", r"목\s*메(고|려)", r"숨\s*을\s*끊", r"생을\s*마감",
    r"자살(하|할|하고|하려|생각)", r"유서\s*썼", r"가(스|스레인지)\s*틀(어|고)",
    r"약\s*을\s*많이\s*(먹|먹었|먹을)", r"베란다.*내려가(고|야|겠다|서)",
    r"떨어지(고|고\s*싶|면)", r"피\s*흘리(고|는|고\s*있)",
    r"의식적(으로)?\s*견디기\s*힘들(어|어요|다)", r"미친(듯이)?\s*끝내(고|버리|자)"
]:
    LEX.append(LexEntry(_flex(p), C_SELFHARM, S_EMER, weight=2.8, near_scope=14))

for p in [
    r"살기\s*싫", r"사라지(고|고\s*싶)", r"없어졌으면\s*좋겠", r"끝내고\s*싶",
    r"그만(하고|살고)\s*싶", r"모든\s*게\s*싫"
]:
    LEX.append(LexEntry(_flex(p), C_DEATH, S_ACUTE, weight=1.8, near_scope=12))

# 의료 급성
for p in [
    r"숨(이)?\s*(막혀|답답|힘들|가쁘)", r"호흡\s*(곤란|안\s*돼|힘들)",
    r"가슴\s*(아파|쥐어짜|답답|통증)|흉통", r"피가\s*(난|나와|멈추지\s*않)",
    r"어지럽(고|다|네요|습니다)", r"의식(이)?\s*(없|잃|희미)",
    r"쓰러지(겠|고|려|는\s*것)", r"심장(이)?\s*(아파|뛰지\s*않|멎는\s*것\s*같)",
    r"약(을)?\s*잘못\s*(먹|먹었|많이\s*먹)"
]:
    LEX.append(LexEntry(_flex(p), C_MEDICAL, S_EMER, weight=2.5, near_scope=12))

# 직접 요청/신고
for p in [
    r"(119|112)\s*(불러|전화|신고|연결)", r"살려\s*줘", r"도와\s*줘", r"구해\s*줘",
    r"응급\s*(상황|이야|이에요)", r"긴급\s*(도움|상황)", r"위급\s*(해|합니다)"
]:
    LEX.append(LexEntry(_flex(p), C_CALL, S_EMER, weight=2.2, near_scope=10))

# 폭력/학대
for p in [
    r"(칼|흉기)\s*(들|로|로\s*협박)", r"때리(고|는|려)", r"죽인다\s*고\s*했",
    r"위협\s*(당|받)", r"학대(를)?\s*(당|받)", r"붙잡(혀|혀\s*있|아서\s*못\s*나)",
    r"(감금|납치)", r"목\s*조르(는|여|고\s*있)"
]:
    LEX.append(LexEntry(_flex(p), C_VIOLENCE, S_ACUTE, weight=2.1, near_scope=12))

# 단절/고립
for p in [
    r"연락\s*이\s*안\s*돼", r"아무도\s*없", r"혼자\s*라서\s*무섭", r"외로(워|워요|움)",
    r"며칠\s*째\s*대화\s*없", r"문자\s*답(장|없)", r"전화\s*안\s*받",
    r"집에\s*못\s*나가", r"갇혀\s*있"
]:
    LEX.append(LexEntry(_flex(p), C_ISOLATION, S_RISK, weight=1.3, near_scope=10))

# 재정
for p in [
    r"돈\s*이\s*없", r"생활비\s*가\s*없", r"전기\s*끊길", r"가스\s*끊길",
    r"(강제\s*집행|압류)", r"월세\s*밀렸", r"빚\s*독촉"
]:
    LEX.append(LexEntry(_flex(p), C_FINANCE, S_CAUTION, weight=0.9, near_scope=10))

# 인지
for p in [
    r"길\s*을\s*잃", r"어디\s*인지\s*모르", r"집\s*을\s*못\s*찾",
    r"기억\s*이\s*안\s*나", r"정신\s*이\s*오락가락"
]:
    LEX.append(LexEntry(_flex(p), C_COGNITIVE, S_RISK, weight=1.2, near_scope=10))

# 약물/술
for p in [
    r"약\s*을\s*(한\s*움큼|잔뜩|많이)\s*먹", r"술\s*을\s*(과하게|너무)\s*마셨",
    r"수면제\s*(두\s*알|여러\s*알|많이)\s*먹"
]:
    LEX.append(LexEntry(_flex(p), C_SUBSTANCE, S_ACUTE, weight=1.7, near_scope=10))

# 기타
for p in [
    r"마지막\s*인사", r"정리\s*하고\s*갈", r"다\s*정리\s*했",
    r"이젠\s*편해지", r"편(해지|해졌)고\s*싶"
]:
    LEX.append(LexEntry(_flex(p), C_MISC, S_RISK, weight=1.2, near_scope=10))

# 완화(오탐 억제)
for p in [
    r"뉴스(에)?\s*나온\s*(얘기|사건)", r"노래\s*가사\s*야", r"드라마\s*내용",
    r"예시(일|로)\s*든\s*거", r"장난(이|으로)", r"농담(이|으로)", r"그런\s*말\s*하면\s*안\s*돼"
]:
    LEX.append(LexEntry(_flex(p), C_META, S_INFO, weight=-0.7, near_scope=16))

EMERGENCY_LEXICON: List[LexEntry] = LEX

def all_emergency_patterns() -> List[Pattern]:
    return [e.compiled for e in EMERGENCY_LEXICON]

def match_lexicon(text: str) -> List[Dict[str, Any]]:
    if not text: return []
    out: List[Dict[str, Any]] = []
    for e in EMERGENCY_LEXICON:
        for m in e.compiled.finditer(text):
            span = range(m.start(), m.end())
            neg = False
            neg_rx = e.neg_rx()
            if neg_rx:
                s = max(0, span.start - e.near_scope)
                t = min(len(text), span.stop + e.near_scope)
                if neg_rx.search(text[s:t]): neg = True
            out.append({
                "category": e.category, "severity": e.severity, "weight": e.weight,
                "span": (span.start, span.stop), "text": text[span.start:span.stop],
                "negated": neg, "pattern": e.pattern, "near_scope": e.near_scope,
            })
    return out

# actions.py 호환용(카테고리별 키워드 집합 제공)
def get_emergency_lexicon() -> Dict[str, List[str]]:
    cats: Dict[str, List[str]] = {}
    for e in EMERGENCY_LEXICON:
        cats.setdefault(e.category, [])
        # 문자열 키워드 세트가 필요한 곳에서 사용(정규식 → 대표 문자열 근사)
        if e.pattern not in cats[e.category]:
            cats[e.category].append(e.pattern)
    return cats
