# score/explain.py
import re

# 영어 감정 라벨 → 한국어
_SENTI_KO_MAP = {
    "anxiety": "불안",
    "anger": "분노",
    "sadness": "슬픔",
    "neutral": "중립",
    "happiness": "행복",
    "disgust": "혐오",
    "embarrassment": "당황",
}

def _to_ko(label: str) -> str:
    if not label:
        return ""
    return _SENTI_KO_MAP.get(str(label).lower(), str(label))

def _top2(probs):
    if not probs:
        return []
    pairs = []
    for k, v in probs.items():
        try:
            val = float(v or 0.0)
        except Exception:
            val = 0.0
        pairs.append((_to_ko(k), val))
    return sorted(pairs, key=lambda x: -x[1])[:2]

def _pct(x): 
    return f"{round(100*float(x),1)}%"

def _one_sentence(text: str) -> str:
    if not text:
        return ""
    sents = [s.strip() for s in re.split(r"[.?!]\s*", str(text)) if len(s.strip()) >= 8]
    return sents[0] if sents else str(text)[:110]

def build_reason_text(*, session_text, evidence_text, senti_label, senti_probs,
                      night_norm, burst_norm, gap_norm, n_utts, meanlen_norm, grade):
    emo = _top2(senti_probs)
    emo_txt = ""
    if emo:
        if len(emo) == 1:
            k, v = emo[0]
            emo_txt = f"{k} 신호가 우세({_pct(v)})합니다"
        else:
            (k1, v1), (k2, v2) = emo
            emo_txt = f"{k1}·{k2} 경향({_pct(v1)}, {_pct(v2)})이 뚜렷합니다"

    feat_bits = []
    if (night_norm or 0) >= 0.55:
        feat_bits.append("야간 대화 비율이 높습니다")
    if (burst_norm or 0) >= 0.55:
        feat_bits.append("짧은 간격의 연속 발화가 잦습니다")
    feat_txt = " / ".join(feat_bits)

    L = len(session_text or "")
    len_txt = ""
    if (n_utts or 0) <= 2 or L < 25:
        len_txt = "발화가 짧아 해석 신뢰도를 보수적으로 반영했습니다"
    elif L > 180:
        len_txt = "충분한 길이의 대화가 확보되어 판단 신뢰도가 높게 반영되었습니다"

    evids = []
    if evidence_text:
        evids.append(str(evidence_text).strip())
    s1 = _one_sentence(session_text or "")
    if s1:
        evids.append(s1)

    uniq, seen = [], set()
    for e in evids:
        k = e[:50]
        if k not in seen:
            seen.add(k)
            uniq.append(e if len(e) <= 110 else e[:110] + "…")
    rep_txt = " / ".join(uniq[:2])

    if feat_txt:
        sent1 = f"{emo_txt} {feat_txt}".strip()
        sent2 = f'대표 근거: “{rep_txt}”' if rep_txt else len_txt
    elif emo_txt:
        sent1 = emo_txt
        sent2 = len_txt if len_txt else (f'대표 근거: “{rep_txt}”' if rep_txt else "")
    else:
        sent1 = len_txt if len_txt else "분석 신호가 약해 보수적으로 판단했습니다"
        sent2 = f'대표 근거: “{rep_txt}”' if rep_txt else ""

    return ". ".join([s for s in [sent1, sent2] if s]).strip()
