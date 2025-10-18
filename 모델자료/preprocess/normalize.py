# ==========================================================
# normalize2.py
# 돌봄인형 발화 데이터 전처리 + 윈도우링 (저장 X, DataFrame 반환)
#  - ID 정수 강제: 쉼표 제거 → 숫자 변환 → Int64 캐스팅(소수점 버림)
#  - 텍스트 정규화(ko 규칙): 한글/숫자/공백 + 숫자 내 , . % 유지
# ==========================================================
import re
import numpy as np
import pandas as pd
from datetime import timedelta
from sklearn.preprocessing import MinMaxScaler

# -----------------------------
# 하이퍼파라미터 (필요 시 수정)
# -----------------------------
N_TURNS_DEFAULT = 10           # 윈도우 턴 수
TIME_WINDOW_MIN_DEFAULT = 10   # 윈도우 시간(분)
NIGHT_START_DEFAULT = 22       # 심야 시작 시간
NIGHT_END_DEFAULT = 6          # 심야 종료 시간
BURST_SEC_DEFAULT = 30         # 짧은 발화 간격 (30초)
GAP_SEC_DEFAULT = 300          # 긴 발화 간격 (5분)
MIN_WIN_DEFAULT = 10           # 최소 윈도우 수

# -----------------------------
# 1) 텍스트 정규화 (ko 규칙)
# -----------------------------
def clean_text(text: str) -> str:
    if pd.isna(text):
        return ""
    s = str(text).strip()

    # 1) 허용 문자 1차 필터: 한글/숫자/공백 + , . %
    s = re.sub(r"[^가-힣0-9.,%\s]", " ", s)

    # 2) 토큰 단위로 '숫자 문맥'만 , . % 유지
    #    허용 숫자 패턴:
    #      - \d{1,3}(,\d{3})+(\.\d+)?%?   (천단위 콤마, 선택적 소수/퍼센트)
    #      - \d+\.\d+%?                  (소수, 선택적 %)
    #      - \d+%?                       (정수, 선택적 %)
    toks = s.split()
    keep = []
    for tok in toks:
        if (re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?%?", tok)
            or re.fullmatch(r"\d+\.\d+%?", tok)
            or re.fullmatch(r"\d+%?", tok)):
            keep.append(tok)
        else:
            # 숫자 문맥이 아니면 , . % 제거
            tok = tok.replace(",", " ").replace("%", " ")
            if not re.fullmatch(r"\d+\.\d+", tok):
                tok = tok.replace(".", " ")
            keep.append(tok)
    s = " ".join(keep)

    # 3) 공백 정리
    s = re.sub(r"\s+", " ", s).strip()
    return s

# -----------------------------
# 2) 윈도우링 및 파생변수 생성
# -----------------------------
def calculate_window_features(texts, times, night_start, night_end, burst_sec, gap_sec):
    # 문장 길이 파생
    text_lengths = [len(t) for t in texts]
    # 시간간격(초) 파생
    gaps = [(t2 - t1).total_seconds() for t1, t2 in zip(times[:-1], times[1:])]
    # 심야(예: 22~06시)
    night_count = sum((t.hour >= night_start or t.hour < night_end) for t in times)
    # burst: 짧은 gap(예: 30초 이하)인 연속 발화
    burst_count = sum(g <= burst_sec for g in gaps) if gaps else 0
    # long_gap: 긴 gap(예: 5분=300초 이상)인 발화
    long_gap_count = sum(g >= gap_sec for g in gaps) if gaps else 0

    features = {
        "mean_length": np.mean(text_lengths) if text_lengths else 0.0,
        "std_length": np.std(text_lengths) if text_lengths else 0.0,
        "mean_gap": np.mean(gaps) if gaps else 0.0,
        "max_gap": np.max(gaps) if gaps else 0.0,
        "min_gap": np.min(gaps) if gaps else 0.0,
        "night_ratio": night_count / len(times) if times else 0.0,
        "burst_ratio": burst_count / len(gaps) if gaps else 0.0,
        "gap_ratio": long_gap_count / len(gaps) if gaps else 0.0,
    }
    return features

def make_windows(df: pd.DataFrame,
                 n_turns: int = N_TURNS_DEFAULT,
                 time_window_min: int = TIME_WINDOW_MIN_DEFAULT,
                 night_start: int = NIGHT_START_DEFAULT,
                 night_end: int = NIGHT_END_DEFAULT,
                 burst_sec: int = BURST_SEC_DEFAULT,
                 gap_sec: int = GAP_SEC_DEFAULT,
                 min_win: int = MIN_WIN_DEFAULT
                 ) -> pd.DataFrame:
    """돌봄인형 발화데이터를 n턴/시간단위로 묶기 + 파생변수 + 조건부 z-score + MinMax 정규화"""
    assert {"doll_id", "uttered_at", "text"} <= set(df.columns), \
        "입력 데이터에 'doll_id', 'uttered_at', 'text' 컬럼이 필요합니다."

    df = df.sort_values(["doll_id", "uttered_at"], kind="mergesort").reset_index(drop=True)
    windows = []

    for doll_id, sub in df.groupby("doll_id", dropna=False):
        texts, times = [], []
        start_ts = None

        for _, row in sub.iterrows():
            txt, ts = clean_text(row["text"]), row["uttered_at"]
            if not txt or pd.isna(ts):
                continue
            if start_ts is None:
                start_ts = ts

            texts.append(txt)
            times.append(ts)

            # 윈도우 종료 조건
            if len(texts) >= n_turns or (ts - start_ts) >= timedelta(minutes=time_window_min):
                # ---파생변수 계산---
                if times:
                    features = calculate_window_features(texts, times, night_start, night_end, burst_sec, gap_sec)
                    features.update({
                        "doll_id": doll_id,
                        "start_ts": start_ts,
                        "end_ts": times[-1],
                        "n_utts": len(texts),
                        "session_text": " ".join(texts),
                    })
                    windows.append(features)
                texts, times = [], []
                start_ts = None

        if texts:
            # 미완 윈도우 처리
            features = calculate_window_features(texts, times, night_start, night_end, burst_sec, gap_sec)
            features.update({
                "doll_id": doll_id,
                "start_ts": start_ts,
                "end_ts": times[-1],
                "n_utts": len(texts),
                "session_text": " ".join(texts),
            })
            windows.append(features)

    win_df = pd.DataFrame(windows)
    if not win_df.empty:
        win_df["window_id"] = win_df.groupby("doll_id").cumcount() + 1
        feature_cols = [
            "mean_length", "std_length", "mean_gap", "max_gap", "min_gap",
            "night_ratio", "burst_ratio", "gap_ratio"
        ]
        # 전체 코호트 기준 평균/표준편차
        cohort_mean = win_df[feature_cols].mean()
        cohort_std = win_df[feature_cols].std(ddof=0).replace(0, 1).fillna(1)

        # 사용자별 윈도우 개수 확인
        win_count = win_df.groupby("doll_id").size()
        win_df["win_count"] = win_df["doll_id"].map(win_count)

        # 사용자별 z-score 계산 (win_count >= 10)
        for col in feature_cols:
            user_mean = win_df.groupby("doll_id")[col].transform("mean")
            user_std = win_df.groupby("doll_id")[col].transform("std").replace(0,1).fillna(1)
            z_col = f"{col}_z"

            # 사용자별 z-score
            z_user = (win_df[col] - user_mean) / user_std
            # 전체 코호트 z-score
            z_cohort = (win_df[col] - cohort_mean[col]) / cohort_std[col]
            # 조건부 적용: win_count >= 10 → 사용자, 아니면 코호트
            win_df[z_col] = np.where(
                win_df["win_count"] >= min_win,
                z_user,
                z_cohort
            )
            win_df[z_col] = win_df[z_col].fillna(0) # 여전히 NaN이면 0으로 대체

        # MinMax 정규화 (0~1)
        z_cols = [f"{col}_z" for col in feature_cols]
        scaler = MinMaxScaler(feature_range=(0, 1))
        win_df[[f"{col}_norm" for col in feature_cols]] = scaler.fit_transform(win_df[z_cols])

        # 반환 컬럼 정리
        win_df = win_df[["doll_id", "window_id", "start_ts", "end_ts", "n_utts", "session_text"] +
                        [f"{col}_norm" for col in feature_cols]]

    return win_df

# -----------------------------
# 3) 메인 엔드포인트 (파일→전처리→DataFrame)
# -----------------------------
def preprocess_and_window(input_path: str,
                          n_turns: int = N_TURNS_DEFAULT,
                          time_window_min: int = TIME_WINDOW_MIN_DEFAULT) -> pd.DataFrame:
    """입력파일 전처리 후 윈도우링 DataFrame 반환 (저장 없음)"""
    print(f"[LOAD] {input_path}")

    # 3-1) 로딩 (ID를 우선 문자열로 읽고 쉼표 제거)
    if input_path.lower().endswith(".xlsx"):
        df = pd.read_excel(
            input_path,
            converters={"id": str, "아이디": str, "doll_id": str}
        )
    else:
        df = pd.read_csv(
            input_path,
            dtype={"id": "string", "아이디": "string", "doll_id": "string"}
        )

    # 3-2) 컬럼 통합
    df = df.rename(columns={
        "id": "doll_id", "아이디": "doll_id",
        "발화시간": "uttered_at", "time": "uttered_at", "uttered_time": "uttered_at",
        "발화내용": "text", "내용": "text"
    })

    # 3-3) doll_id 정수 강제: 쉼표 제거 → 숫자 변환 → Int64(소수점 버림)
    if "doll_id" in df.columns:
        # 쉼표 제거 (ex: "1,234.0" → "1234.0")
        df["doll_id"] = df["doll_id"].astype(str).str.replace(",", "", regex=False).str.strip()
        # 숫자 변환 (실수도 허용) → Int64로 캐스팅(소수점 버림)
        doll_id_num = pd.to_numeric(df["doll_id"], errors="coerce")
        df["doll_id"] = doll_id_num.astype("Int64")  # <NA> 유지 가능한 정수 dtype

    # 3-4) 타입/결측 정리
    df["uttered_at"] = pd.to_datetime(df["uttered_at"], errors="coerce")
    df["text"] = df["text"].astype(str)

    # 필수 결측 제거 (doll_id가 <NA>인 것도 제거)
    df = df.dropna(subset=["doll_id", "uttered_at", "text"])
    df = df[df["text"].str.strip() != ""]

    print(f"[INFO] 로드 후 shape: {df.shape}")
    print(f"[INFO] 윈도우링 중... (n_turns={n_turns}, time_window_min={time_window_min})")

    return make_windows(df, n_turns=n_turns, time_window_min=time_window_min)
