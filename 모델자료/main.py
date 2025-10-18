# main.py
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
import sys
import ast
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from preprocess.normalize import preprocess_and_window
from emergency_classfication_model.inference import predict_sessions as predict_emg
from sentiment_classfication_model.inference import predict_df as predict_sen

from score.calibrator import ScoreCalibrator, CalibratorConfig
from score.fusion import fuse
from score.thresholds import Thresholds, to_grade
from score.actions import recommend
from score.display import make_confidence
from score.explain import build_reason_text


def _safe_probs(x):
    if isinstance(x, dict):
        return {k: float(v) for k, v in x.items()}
    if isinstance(x, str):
        try:
            v = ast.literal_eval(x)
            return {k: float(v) for k, v in v.items()} if isinstance(v, dict) else {}
        except Exception:
            return {}
    return {}

def _key(id_val, sid_val):
    def _to_int(v):
        try:
            if pd.isna(v):
                return None
            return int(v)
        except Exception:
            return None
    return (_to_int(id_val), _to_int(sid_val))

def _build_map(df, key_cols, take_cols):
    m = {}
    if df is None or df.empty:
        return m
    kc1, kc2 = key_cols
    for _, r in df.iterrows():
        k = _key(r.get(kc1), r.get(kc2))
        if k not in m:
            m[k] = {}
        for c in take_cols:
            if c in df.columns:
                m[k][c] = r.get(c)
    return m

def _neg_context_from_probs(p):
    if not p:
        return 0.0
    neg_keys = ["anxiety", "sadness", "anger", "disgust", "embarrassment"]
    s = sum(float(p.get(k, 0.0) or 0.0) for k in neg_keys)
    return max(0.0, min(1.0, s))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="입력 파일(.xlsx/.csv)")
    ap.add_argument("--top", type=int, default=10, help="미리보기 행 수 (0=전체)")
    ap.add_argument("--save", type=str, default="", help="최종 결과 CSV 저장 경로")
    args = ap.parse_args()

    sess = preprocess_and_window(args.input)
    if "id" not in sess.columns and "doll_id" in sess.columns:
        sess = sess.rename(columns={"doll_id": "id"})
    if "session_id" not in sess.columns:
        if "window_id" in sess.columns:
            sess["session_id"] = sess["window_id"]
        else:
            sess["session_id"] = sess.groupby("id").cumcount() + 1

    sess_cols = [
        "id", "session_id", "window_id", "start_ts", "end_ts", "n_utts", "session_text",
        "night_ratio_norm", "burst_ratio_norm", "gap_ratio_norm",
        "mean_length_norm", "std_length_norm", "mean_gap_norm", "max_gap_norm", "min_gap_norm",
    ]
    sess = sess[[c for c in sess_cols if c in sess.columns]].copy()
    if "session_text" not in sess.columns:
        sess["session_text"] = ""
    sess["session_text"] = sess["session_text"].fillna("")

    emg_out = predict_emg(sess)
    try:
        sen_out = predict_sen(sess, text_col="session_text")
    except Exception as e:
        print(f"[INFO] Sentiment prediction skipped: {e}")
        sen_out = pd.DataFrame()

    if isinstance(emg_out, pd.DataFrame) and {"emg_score", "emg_label"} <= set(emg_out.columns):
        cal = ScoreCalibrator(CalibratorConfig())
        try:
            cal.fit_emergency(emg_out["emg_score"].values, emg_out["emg_label"].values)
            emg_out["emg_score_cal"] = emg_out["emg_score"].apply(cal.apply_emergency)
        except Exception as e:
            print(f"[WARN] Calibration skipped: {e}")
            emg_out["emg_score_cal"] = emg_out["emg_score"]
    else:
        if isinstance(emg_out, pd.DataFrame):
            emg_out["emg_score_cal"] = emg_out.get("emg_score", 0.0)

    if isinstance(emg_out, pd.DataFrame) and "id" not in emg_out.columns and "doll_id" in emg_out.columns:
        emg_out = emg_out.rename(columns={"doll_id": "id"})
    if isinstance(emg_out, pd.DataFrame) and "session_id" not in emg_out.columns and "window_id" in emg_out.columns:
        emg_out["session_id"] = emg_out["window_id"]

    if isinstance(sen_out, pd.DataFrame) and "id" not in sen_out.columns and "doll_id" in sen_out.columns:
        sen_out = sen_out.rename(columns={"doll_id": "id"})
    if isinstance(sen_out, pd.DataFrame) and "session_id" not in sen_out.columns and "window_id" in sen_out.columns:
        sen_out["session_id"] = sen_out["window_id"]

    emg_map = _build_map(
        emg_out, key_cols=["id", "session_id"],
        take_cols=["emg_label", "emg_score", "emg_score_cal", "emg_evidence"]
    )
    sen_map = _build_map(
        sen_out, key_cols=["id", "session_id"],
        take_cols=["label", "probs", "evidence_text"]
    )

    prev_neg_ctx = {}
    thr = Thresholds()
    out_rows = []

    sess = sess.sort_values(["id", "session_id"]).reset_index(drop=True)

    for _, s in sess.iterrows():
        idv = s.get("id")
        sid = s.get("session_id")
        key = _key(idv, sid)

        session_text = str(s.get("session_text") or "")
        n_utts = int(s.get("n_utts") or 0)
        feats = {
            "night_ratio_norm": float(s.get("night_ratio_norm", 0.0) or 0.0),
            "burst_ratio_norm": float(s.get("burst_ratio_norm", 0.0) or 0.0),
            "gap_ratio_norm": float(s.get("gap_ratio_norm", 0.0) or 0.0),
            "mean_length_norm": float(s.get("mean_length_norm", 0.5) or 0.5),
        }

        e = emg_map.get(key, {})
        emg_prob_cal = float(e.get("emg_score_cal", e.get("emg_score", 0.0)) or 0.0)
        emg_evd = e.get("emg_evidence")

        sen = sen_map.get(key, {})
        senti_probs = _safe_probs(sen.get("probs"))
        senti_label = sen.get("label")
        senti_evd = sen.get("evidence_text")

        prev_ctx = float(prev_neg_ctx.get(idv, 0.0))

        fused = fuse(
            emg_prob_cal=emg_prob_cal,
            senti_probs=senti_probs,
            derived_feats=feats,
            session_text=session_text,
            n_utts=n_utts,
            evidence_text=emg_evd,
            thresholds=thr,
            prev_neg_ctx=prev_ctx,
        )
        risk = float(fused["risk"])
        grade = to_grade(risk, cfg=thr)

        acts = recommend(
            grade,
            night_norm=feats["night_ratio_norm"],
            burst_norm=feats["burst_ratio_norm"],
            gap_norm=feats["gap_ratio_norm"],
            session_text=session_text
        )

        confidence = make_confidence(
            risk_adj=risk,
            emg_soft=emg_prob_cal,
            quality=fused.get("quality", 1.0),
            senti_probs=senti_probs,
            thresholds=thr,
            n_utts=n_utts,
            meanlen_norm=feats["mean_length_norm"],
            session_text=session_text,
        )

        reason = build_reason_text(
            session_text=session_text,
            evidence_text=senti_evd or emg_evd,
            senti_label=senti_label,
            senti_probs=senti_probs,
            night_norm=feats["night_ratio_norm"],
            burst_norm=feats["burst_ratio_norm"],
            gap_norm=feats["gap_ratio_norm"],
            n_utts=n_utts,
            meanlen_norm=feats["mean_length_norm"],
            grade=grade,
        )

        out_rows.append({
            "id": idv,
            "session_id": sid,
            "session_text": session_text,
            "risk_grade": grade.value if hasattr(grade, "value") else str(grade),
            "confidence": float(confidence),
            "reason": reason,
            "recommendation": " | ".join(acts),
        })

        prev_neg_ctx[idv] = _neg_context_from_probs(senti_probs)

    final = pd.DataFrame(out_rows)
    final = final[["id", "session_id", "session_text", "risk_grade", "confidence", "reason", "recommendation"]]

    with pd.option_context("display.max_colwidth", 160, "display.width", 220):
        print("\n[FINAL OUTPUT]")
        topn = args.top if args.top > 0 else len(final)
        print(final.head(topn).to_string(index=False))

    if args.save:
        final.to_csv(args.save, index=False, encoding="utf-8-sig")
        print(f"\n[SAVED] {args.save} (utf-8-sig)")

if __name__ == "__main__":
    main()
