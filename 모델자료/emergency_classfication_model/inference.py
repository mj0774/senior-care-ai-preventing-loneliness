# emergency_classfication_model/inference.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    PreTrainedTokenizerFast,
)

from emergency_classfication_model.parameter import get_model_config, DEVICE

# -----------------------------
# Utils
# -----------------------------
def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))

def _ensure_chunk_lists(enc: Dict[str, Any]) -> Tuple[List[List[int]], List[List[int]], List[List[Tuple[int,int]]]]:
    ids = enc["input_ids"]; att = enc["attention_mask"]; off = enc.get("offset_mapping", None)
    if isinstance(ids[0], list):
        ids_list, att_list, offs_list = ids, att, off
    else:
        ids_list, att_list, offs_list = [ids], [att], [off] if off is not None else None
    if offs_list is None or (offs_list and offs_list[0] is None):
        offs_list = [[(0, 0)] * len(x) for x in ids_list]
    return ids_list, att_list, offs_list

def _agg_p90_max(probs: List[float], p: int, w_p: float, w_max: float) -> float:
    if not probs: return 0.0
    return float(w_p * float(np.percentile(probs, p)) + w_max * float(max(probs)))

# -----------------------------
# PyTorch 2.6-safe bundle loader
# -----------------------------
from torch import serialization as _tser
try:
    from contextlib import nullcontext
except ImportError:
    class nullcontext:
        def __enter__(self): return self
        def __exit__(self, *args): return False

def _load_bundle_strict(pt_path: Path):
    """
    PyTorch 2.6 호환: safe globals + weights_only=False 로 번들을 로드
    - export_pt.py의 dict 번들 또는 state_dict-only 파일 모두 지원
    """
    try:
        import torch.torch_version as _ttv
        _tser.add_safe_globals([_ttv.TorchVersion])
        ctx = _tser.safe_globals([_ttv.TorchVersion])
    except Exception:
        ctx = nullcontext()
    try:
        with ctx:
            return torch.load(str(pt_path), map_location="cpu", weights_only=False)
    except TypeError:
        with ctx:
            return torch.load(str(pt_path), map_location="cpu")

# -----------------------------
# Tokenizer loader (folder/file 모두 지원)
# -----------------------------
def _load_tokenizer(tokdir: Path | str | None, base_ckpt: str):
    """
    tokdir가:
      - 디렉터리: tokenizer_config.json 있으면 AutoTokenizer, 없고 tokenizer.json만 있으면 Fast로 직접 로드
      - 파일(tokenizer.json): Fast로 직접 로드
      - None/불가: base_ckpt에서 로드
    """
    if tokdir:
        p = Path(tokdir)
        if p.is_file() and p.name == "tokenizer.json":
            return PreTrainedTokenizerFast(tokenizer_file=str(p))
        if p.is_dir():
            tc = p / "tokenizer_config.json"
            tj = p / "tokenizer.json"
            if tc.exists():
                return AutoTokenizer.from_pretrained(str(p))
            if tj.exists():
                return PreTrainedTokenizerFast(tokenizer_file=str(tj))
    return AutoTokenizer.from_pretrained(base_ckpt)

# -----------------------------
# Model container (singleton)
# -----------------------------
class _EmgModel:
    def __init__(self):
        cfg = get_model_config("emergency")
        self.base_ckpt = cfg.base_ckpt
        self.bundle_pt: Path = cfg.bundle_pt
        self.tokdir: Path | None = cfg.tokenizer_dir
        self.policy = {
            "normalize": cfg.inference.normalize,
            "max_len":   cfg.inference.max_len,
            "stride":    cfg.inference.stride,
            "aggregate": {
                "rule": cfg.inference.aggregate.rule,
                "p":    cfg.inference.aggregate.p,
                "w_p":  cfg.inference.aggregate.w_p,
                "w_max":cfg.inference.aggregate.w_max,
            },
            "thresholds": dict(cfg.inference.thresholds),
        }

        assert self.bundle_pt.exists(), f"[ERROR] bundle PT not found: {self.bundle_pt}"
        bundle = _load_bundle_strict(self.bundle_pt)

        # dict 번들이면 state_dict 추출, 아니면 state_dict-only로 간주
        if isinstance(bundle, dict) and "state_dict" in bundle:
            state_dict = bundle["state_dict"]
        else:
            state_dict = bundle

        # 스켈레톤 로드 후 주입
        model = AutoModelForSequenceClassification.from_pretrained(
            self.base_ckpt, num_labels=1, problem_type="single_label_classification"
        )
        model.load_state_dict(state_dict)
        self.model = model.to(DEVICE).eval()

        # 토크나이저 로드 (폴더/파일/베이스 자동 판별)
        self.tokenizer = _load_tokenizer(self.tokdir, self.base_ckpt)

    @property
    def threshold(self) -> float:
        return float(self.policy.get("thresholds", {}).get("emergency", 0.66))

_EMG_SINGLETON: _EmgModel | None = None
def _get_emg_model() -> _EmgModel:
    global _EMG_SINGLETON
    if _EMG_SINGLETON is None:
        _EMG_SINGLETON = _EmgModel()
    return _EMG_SINGLETON

# -----------------------------
# Predict one session
# -----------------------------
def _predict_one(session_text: str, emg: _EmgModel) -> Dict[str, Any]:
    enc = emg.tokenizer(
        str(session_text),
        max_length=emg.policy.get("max_len", 96),
        truncation=True,
        stride=emg.policy.get("stride", 32),
        padding=False,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        return_tensors=None,
    )
    ids_list, att_list, offs_list = _ensure_chunk_lists(enc)

    probs: List[float] = []
    with torch.no_grad():
        for ids, att in zip(ids_list, att_list):
            out = emg.model(
                input_ids=torch.tensor([ids], device=DEVICE),
                attention_mask=torch.tensor([att], device=DEVICE),
            )
            logit = float(out.logits.squeeze(1).detach().cpu().numpy()[0])
            probs.append(_sigmoid(logit))

    agg = emg.policy["aggregate"]
    score = _agg_p90_max(probs, p=int(agg["p"]), w_p=float(agg["w_p"]), w_max=float(agg["w_max"]))
    th = emg.threshold
    label = int(score >= th)

    # evidence: 최고 확률 청크 스팬에서 원문 택
    evidence = None
    if probs:
        best_idx = int(np.argmax(probs))
        spans = [(s, e) for (s, e) in offs_list[best_idx] if not (s == 0 and e == 0)]
        if spans:
            s = min(s for s, _ in spans); e = max(e for _, e in spans)
            evidence = str(session_text)[s:e].strip()

    return {
        "emg_score": round(score, 6),
        "emg_label": label,
        "emg_evidence": evidence,
        "emg_chunk_probs": json.dumps([round(float(p), 6) for p in probs], ensure_ascii=False),
    }

# -----------------------------
# Public API
# -----------------------------
def predict_sessions(sess_df: pd.DataFrame) -> pd.DataFrame:
    """
    입력: 세션 단위 DF(최소 'session_text' 필요; 없으면 'text'를 사용)
    출력: emg_* 컬럼이 추가된 DF(복사본 반환)
    """
    if "session_text" not in sess_df.columns:
        if "text" in sess_df.columns:
            work = sess_df.rename(columns={"text": "session_text"}).copy()
        else:
            raise ValueError("입력 DataFrame에 'session_text' 컬럼이 필요합니다.")
    else:
        work = sess_df.copy()

    emg = _get_emg_model()
    rows = [_predict_one(r["session_text"], emg) for _, r in work.iterrows()]
    add = pd.DataFrame(rows, index=work.index)
    return pd.concat([work, add], axis=1)

# (옵션) 단독 실행 테스트
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="세션 CSV/Excel (session_text 컬럼 포함)")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    if args.input.lower().endswith(".xlsx"):
        df = pd.read_excel(args.input)
    else:
        df = pd.read_csv(args.input)

    out = predict_sessions(df)
    show_k = min(args.top, len(out))
    cols = [c for c in [
        "session_id","id","start_ts","end_ts","n_utts",
        "emg_score","emg_label","emg_threshold","emg_evidence"
    ] if c in out.columns]
    with pd.option_context("display.max_colwidth", 160, "display.width", 220):
        print(out.head(show_k)[cols].to_string(index=False))
