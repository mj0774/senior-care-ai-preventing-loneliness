# emotion_classification_model/inference.py
# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .parameter import (
    CFG,
    ID2LABEL,
    load_tokenizer,
    build_model_from_pt,
)

# ==========================
# 출력 스키마
# ==========================
@dataclass
class SentimentOutput:
    """감성 7클래스 모델 결과"""
    label: str                       # 예: "anger"
    probs: Dict[str, float]          # 각 라벨별 확률, 합계≈1.0 (영문 라벨 키)
    evidence_text: Optional[str] = None

# 한국어 → 영문 라벨 매핑
KOR2EN: Dict[str, str] = {
    "불안": "anxiety",
    "슬픔": "sadness",
    "분노": "anger",
    "당황": "embarrassment",
    "혐오": "disgust",
    "중립": "neutral",
    "행복": "happiness",
}

# ==========================================================
# 유틸: 윈도우 인코딩 (고정 길이 + stride)
# ==========================================================
def _encode_fixed_windows(
    tokenizer,
    model,
    text: str,
    max_len: int,
    stride: int,
) -> List[Dict[str, Any]]:
    text = text or ""
    max_pos = getattr(getattr(model, "config", None), "max_position_embeddings", 512) or 512
    max_len = min(max_len, int(max_pos))

    specials = tokenizer.num_special_tokens_to_add(pair=False)
    usable   = max(1, max_len - specials)
    step     = max(1, usable - stride)

    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) == 0:
        prep = tokenizer.prepare_for_model(
            [],
            add_special_tokens=True,
            max_length=max_len,
            truncation=True,
            padding=False,
            return_attention_mask=True,
        )
        return [{"input_ids": prep["input_ids"], "attention_mask": prep["attention_mask"], "win_idx": 0}]

    slices, start, k = [], 0, 0
    while True:
        chunk = ids[start : start + usable]
        if len(chunk) == 0:
            break
        prep = tokenizer.prepare_for_model(
            chunk,
            add_special_tokens=True,
            max_length=max_len,
            truncation=True,
            padding=False,
            return_attention_mask=True,
        )
        slices.append({"input_ids": prep["input_ids"], "attention_mask": prep["attention_mask"], "win_idx": k})
        k += 1
        if start + usable >= len(ids):
            break
        start += step
    return slices


def _pad_batch(wins: List[Dict[str, Any]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if not wins:
        return torch.empty(0, 0, dtype=torch.long), torch.empty(0, 0, dtype=torch.long)
    maxlen = max(len(w["input_ids"]) for w in wins)
    X, M = [], []
    for w in wins:
        ids, am = w["input_ids"], w["attention_mask"]
        pad_n = maxlen - len(ids)
        X.append(ids + [pad_id] * pad_n)
        M.append(am + [0] * pad_n)
    return torch.tensor(X), torch.tensor(M)

# ==========================================================
# 집계 규칙: max / p90 / p90_max
# ==========================================================
def _aggregate_window_logits(
    logits_all: torch.Tensor,
    rule: str = "p90_max",
    p: int = 90,
    w_p: float = 0.7,
    w_max: float = 0.3,
) -> torch.Tensor:
    rule = (rule or "p90_max").lower()
    if logits_all.ndim != 2:
        raise ValueError("logits_all must be (n_win, C)")
    if logits_all.size(0) == 1:
        return logits_all[0]

    if rule == "max":
        return logits_all.max(0).values
    elif rule == "p90":
        return torch.quantile(logits_all, q=p / 100.0, dim=0)
    else:  # p90_max (기본)
        q = torch.quantile(logits_all, q=p / 100.0, dim=0)
        m = logits_all.max(0).values
        return w_p * q + w_max * m

# ==========================================================
# 어텐션 스코어링 (윈도우별 스칼라)
# ==========================================================
def _attention_scores_for_windows(
    model,
    tokenizer,
    wins: List[Dict[str, Any]],
    device: torch.device,
    batch: int,
    agg: str = "mean",  # "mean" | "max"
) -> List[float]:
    if not wins:
        return []
    scores: List[float] = []
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    for i in range(0, len(wins), batch):
        chunk = wins[i : i + batch]
        X, M = _pad_batch(chunk, pad_id)
        if X.numel() == 0:
            scores.extend([0.0] * len(chunk))
            continue

        X = X.to(device)
        M = M.to(device)

        out = model(input_ids=X, attention_mask=M, output_attentions=True)
        if getattr(out, "attentions", None) is None:
            scores.extend([0.0] * X.size(0))
            continue

        # list[L] of (B, n_heads, S, S) → head mean → rollout
        layers = [a.mean(dim=1) for a in out.attentions]  # [(B,S,S)] * L
        rollout = layers[0]
        for l in range(1, len(layers)):
            rollout = torch.matmul(layers[l], rollout)

        cls_to_tok = rollout[:, 0, :]  # (B, S)
        cls_to_tok = cls_to_tok.detach().cpu()
        M_cpu = M.detach().cpu()

        for bi in range(cls_to_tok.size(0)):
            mask = M_cpu[bi].bool()
            valid = torch.where(mask)[0]
            if len(valid) > 2:
                span = cls_to_tok[bi, valid[1:-1]]  # [CLS]/[SEP] 제외
            else:
                span = cls_to_tok[bi, mask]
            # 정규화
            denom = (span.max() - span.min()).item() if torch.is_tensor(span) else (max(span) - min(span) + 1e-9)
            denom = denom if denom != 0 else 1e-9
            span = (span - span.min()) / denom
            scores.append(float(span.mean() if agg == "mean" else span.max()))
    return scores

# ==========================================================
# 단일 텍스트 추론 (윈도우링 + 집계 + 근거 추출)
# ==========================================================
@torch.inference_mode()
def _infer_one(
    model,
    tokenizer,
    text: str,
    max_len: int,
    stride: int,
    pred_batch: int,
    attn_agg_win: str,
    topk_windows: int,
    agg_rule: str,
    agg_p: int,
    agg_w_p: float,
    agg_w_max: float,
    device: torch.device,
) -> Dict[str, Any]:
    wins = _encode_fixed_windows(tokenizer, model, text, max_len=max_len, stride=stride)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.unk_token_id or 0)

    if not wins:
        # 빈 입력 보호
        C = len(ID2LABEL)
        return {"probs": np.full((C,), 1.0 / C, dtype=np.float32), "pred_id": 0, "evidence_text": None}

    # 로짓 산출
    logits_all, meta = [], []
    for i in range(0, len(wins), pred_batch):
        batch = wins[i : i + pred_batch]
        X, M = _pad_batch(batch, pad_id)
        if X.numel() == 0:
            continue
        out = model(input_ids=X.to(device), attention_mask=M.to(device)).logits
        logits_all.append(out.detach().cpu())
        meta.extend(batch)

    if len(logits_all) == 0:
        C = len(ID2LABEL)
        return {"probs": np.full((C,), 1.0 / C, dtype=np.float32), "pred_id": 0, "evidence_text": None}

    logits_all = torch.cat(logits_all, dim=0)  # (n_win, C)

    # 문서 단위 집계
    global_logits = _aggregate_window_logits(
        logits_all, rule=agg_rule, p=agg_p, w_p=agg_w_p, w_max=agg_w_max
    )
    probs = F.softmax(global_logits, dim=-1).cpu().numpy()
    pred_id = int(np.argmax(probs))

    # 어텐션 기반 윈도우 스코어
    win_scores = _attention_scores_for_windows(
        model=model, tokenizer=tokenizer, wins=wins, device=device, batch=pred_batch, agg=attn_agg_win
    )

    # 근거 Top-1 윈도우 텍스트만 사용
    evidence_text = None
    if len(win_scores) > 0:
        j = int(np.argmax(np.array(win_scores)))
        ids = meta[j]["input_ids"]
        evidence_text = tokenizer.decode(ids, skip_special_tokens=True)

    return {"probs": probs, "pred_id": pred_id, "evidence_text": evidence_text}

# ==========================================================
# 공개 API: DataFrame → DataFrame (SentimentOutput 스키마)
#   - text_col: 텍스트가 들어있는 컬럼명
#   - 반환 컬럼: label(str, 영문) / probs(dict: {label: prob}) / evidence_text(str|None)
# ==========================================================
def predict_df(
    df: pd.DataFrame,
    text_col: str = "session_text",   # 기본값을 "session_text"로 변경
    *,
    max_len: Optional[int] = None,
    stride: Optional[int] = None,
    topk_windows: Optional[int] = None,
    pred_batch: int = 64,
    attn_agg_win: str = "mean",
    agg_rule: str = "p90_max",
    agg_p: int = 90,
    agg_w_p: float = 0.7,
    agg_w_max: float = 0.3,
    probs_as_json: bool = False,
) -> pd.DataFrame:
    """
    전처리 윈도우링 결과(session_text 포함 DataFrame)를 받아 감정 예측을 수행합니다.
    - 입력: doll_id, window_id, start_ts, end_ts, n_utts, session_text
    - 출력: label(영문), probs(dict/json), evidence_text
    """
    # 자동 컬럼 감지 (session_text 기본)
    if text_col not in df.columns:
        for cand in ("session_text", "text", "utterance", "uttered_text"):
            if cand in df.columns:
                text_col = cand
                print(f"[INFO] 입력 컬럼 자동 감지: '{cand}' 사용")
                break
        else:
            raise KeyError(f"텍스트 컬럼을 찾을 수 없습니다. (columns={list(df.columns)[:10]})")

    # ---- 모델/토크나이저 로드 ----
    model = build_model_from_pt()
    tokenizer = load_tokenizer()
    if tokenizer.pad_token is None and tokenizer.unk_token is not None:
        tokenizer.pad_token = tokenizer.unk_token

    # ---- 파라미터 설정 ----
    max_len = int(max_len or getattr(CFG.inference, "max_len", 128))
    stride = int(stride or getattr(CFG.inference, "stride", 32))
    _topk = int(topk_windows or getattr(CFG.inference, "topk_windows", 5))
    device = torch.device(getattr(CFG, "device", "cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device).eval()

    # ---- 추론 실행 ----
    out_label: List[str] = []
    out_probs: List[Dict[str, float] | str] = []
    out_evidence: List[Optional[str]] = []

    for text in df[text_col].astype(str).tolist():
        tmp = _infer_one(
            model=model,
            tokenizer=tokenizer,
            text=text,
            max_len=max_len,
            stride=stride,
            pred_batch=pred_batch,
            attn_agg_win=attn_agg_win,
            topk_windows=_topk,
            agg_rule=agg_rule,
            agg_p=agg_p,
            agg_w_p=agg_w_p,
            agg_w_max=agg_w_max,
            device=device,
        )
        probs = tmp["probs"]
        pred_id = tmp["pred_id"]
        evidence_text = tmp["evidence_text"]

        # ---- 라벨 변환 ----
        probs_dict = {KOR2EN.get(ID2LABEL.get(i, str(i)), str(i)): float(p) for i, p in enumerate(probs)}
        eng_pred = KOR2EN.get(ID2LABEL.get(pred_id, str(pred_id)), str(pred_id))

        # ---- 누적 ----
        out_label.append(eng_pred)
        out_evidence.append(evidence_text)
        out_probs.append(probs_dict if not probs_as_json else json.dumps(probs_dict, ensure_ascii=False))

    # ---- 결과 반환 ----
    res = df.copy()
    res["label"] = out_label
    res["probs"] = out_probs
    res["evidence_text"] = out_evidence
    return res

# ==========================================================
# (옵션) 전처리 모듈 스키마용 래퍼
#  - make_windows 결과 (doll_id, window_id, start_ts, end_ts, n_utts, session_text)
#  - 파일 → 전처리 → 추론 원샷
# ==========================================================
def predict_windows_df(
    df: pd.DataFrame,
    *,
    text_col: str = "session_text",
    **kwargs,
) -> pd.DataFrame:
    """
    전처리 모듈(make_windows) 결과 DF를 입력으로 받아 추론 수행.
    기존 컬럼 유지 + label/probs/evidence_text 추가.
    """
    expected = {"doll_id", "window_id", "start_ts", "end_ts", "n_utts", text_col}
    missing = expected - set(df.columns)
    if missing:
        # 스키마 확인 경고만, 강행
        print(f"[WARN] 예상 스키마 컬럼 누락: {sorted(missing)} (계속 진행합니다)")
    return predict_df(df, text_col=text_col, **kwargs)


def preprocess_and_predict(
    input_path: str,
    *,
    n_turns: int = 10,
    time_window_min: int = 10,
    **kwargs,
) -> pd.DataFrame:
    """
    파일 → 전처리(윈도우링) → 추론까지 원샷.
    preprocess_module.preprocess_and_window 스키마 준수.
    """
    from .preprocess_module import preprocess_and_window

    win_df = preprocess_and_window(
        input_path,
        n_turns=n_turns,
        time_window_min=time_window_min,
    )
    if win_df.empty:
        print("[INFO] 윈도우링 결과가 비었습니다. 빈 DataFrame 반환")
        return win_df

    return predict_windows_df(win_df, text_col="session_text", **kwargs)