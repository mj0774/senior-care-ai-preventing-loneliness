# score/history.py
# -*- coding: utf-8 -*-
"""
사용자별 이전 윈도우의 감정 신호를 약하게 반영하기 위한 히스토리 유틸.
- 부정 정서(고독사/응급 관련) 확률의 EMA(지수이동평균)를 사용자별 시간순으로 계산.
- 현재 윈도우에는 "직전까지"의 EMA를 prev_neg_ema로 제공 (data leakage 방지).
"""
from __future__ import annotations
import pandas as pd
from typing import Dict, Tuple

# 부정 정서로 간주하는 라벨 집합 (모델 probs 키 기준)
NEG_KEYS_DEFAULT = ("anxiety", "sadness", "anger", "disgust", "embarrassment")

def _neg_score_from_probs(prob_dict: dict, neg_keys=NEG_KEYS_DEFAULT) -> float:
    if not isinstance(prob_dict, dict):
        return 0.0
    s = 0.0
    for k in neg_keys:
        v = prob_dict.get(k)
        try:
            s += float(v)
        except Exception:
            continue
    # 모델 확률의 합이 1.0로 normalize되어 있다는 가정하에 s ∈ [0,1] 근사
    return max(0.0, min(1.0, s))

def compute_prev_neg_ema(
    sess_df: pd.DataFrame,
    sen_out: pd.DataFrame,
    alpha: float = 0.6,
    neg_keys = NEG_KEYS_DEFAULT,
    time_col: str = "start_ts",
) -> pd.DataFrame:
    """
    입력:
      - sess_df: 전처리 윈도우 (id, session_id, start_ts 포함)
      - sen_out: 감정 추론 결과 (id, session_id, probs 포함)
    처리:
      - id별로 time_col(없으면 session_id) 기준 정렬
      - 각 윈도우의 neg_score = sum(probs[neg_keys])
      - EMA_t = alpha*neg_t + (1-alpha)*EMA_{t-1}
      - prev_neg_ema는 '직전 시점까지의 EMA'(=shift(1))로 제공
    출력:
      - columns: id, session_id, prev_neg_ema (없을 때 0.0)
    """
    if "id" not in sess_df.columns and "doll_id" in sess_df.columns:
        sess_df = sess_df.rename(columns={"doll_id": "id"})
    if "session_id" not in sess_df.columns:
        sess_df["session_id"] = sess_df.groupby("id").cumcount() + 1

    # sen_out 키 보정
    sen_df = sen_out.copy()
    if "id" not in sen_df.columns and "doll_id" in sen_df.columns:
        sen_df = sen_df.rename(columns={"doll_id": "id"})
    if "session_id" not in sen_df.columns and "window_id" in sen_df.columns:
        sen_df["session_id"] = sen_df["window_id"]

    # 필요한 컬럼만
    base = sess_df[["id","session_id", time_col] if time_col in sess_df.columns else ["id","session_id"]].copy()
    take = sen_df[["id","session_id","probs"]].copy()

    df = base.merge(take, on=["id","session_id"], how="left")
    # 정렬 기준: start_ts 있으면 우선, 없으면 session_id
    if time_col in df.columns and df[time_col].notna().any():
        df = df.sort_values(["id", time_col, "session_id"])
    else:
        df = df.sort_values(["id", "session_id"])

    # neg_score 계산
    df["neg_score"] = df["probs"].apply(lambda x: _neg_score_from_probs(x, neg_keys=neg_keys))

    # EMA 계산 (id별)
    prev_list = []
    for uid, g in df.groupby("id", dropna=False, sort=False):
        ema_vals = []
        ema = 0.0
        for _, row in g.iterrows():
            val = float(row["neg_score"] or 0.0)
            ema = alpha * val + (1.0 - alpha) * ema
            ema_vals.append(ema)
        g = g.copy()
        g["neg_ema"] = ema_vals
        # 직전까지의 EMA(shift 1). 최초는 0.0
        g["prev_neg_ema"] = g["neg_ema"].shift(1).fillna(0.0)
        prev_list.append(g[["id","session_id","prev_neg_ema"]])

    out = pd.concat(prev_list, axis=0, ignore_index=True) if prev_list else pd.DataFrame(columns=["id","session_id","prev_neg_ema"])
    return out
