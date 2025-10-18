# emotion_classification_model/parameter.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import torch
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Any, Optional, List
from transformers import AutoModelForSequenceClassification, DistilBertConfig
from kobert_transformers.tokenization_kobert import KoBertTokenizer

# ==========================================================
# 경로 / 디바이스
# ==========================================================
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

THIS_DIR: Path = Path(__file__).resolve().parent
MODEL_DIR: Path = THIS_DIR
PT_PATH: Path = MODEL_DIR / "pytorch_model.pt"
TOKENIZER_DIR: Path = MODEL_DIR / "tokenizer"

# ==========================================================
# 라벨 스키마 (7감정)
# ==========================================================
ORDERED_LABELS: List[str] = ["불안", "슬픔", "분노", "당황", "혐오", "중립", "행복"]
ID2LABEL: Dict[int, str] = {i: lab for i, lab in enumerate(ORDERED_LABELS)}
LABEL2ID: Dict[str, int] = {v: k for k, v in ID2LABEL.items()}

# ==========================================================
# HuggingFace Config (config.json 대체)
# ==========================================================
def make_hf_config() -> DistilBertConfig:
    """config.json 없이 DistilBERT 설정을 코드로 복원"""
    return DistilBertConfig(
        activation="gelu",
        dim=768,
        hidden_dim=3072,
        dropout=0.1,
        attention_dropout=0.1,
        n_layers=3,
        n_heads=12,
        vocab_size=8002,
        max_position_embeddings=512,
        sinusoidal_pos_embds=False,
        initializer_range=0.02,
        qa_dropout=0.1,
        seq_classif_dropout=0.2,
        tie_weights_=True,
        num_labels=len(ORDERED_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

# ==========================================================
# 추론 정책
# ==========================================================
@dataclass
class InferencePolicy:
    max_len: int = 64
    stride: int = 32
    topk_windows: int = 5
    normalize: str = "ko"

# ==========================================================
# 메인 설정 구조체
# ==========================================================
@dataclass
class ModelConfig:
    key: str = "emotion"
    description: str = "7-클래스 감정 분류 (불안/슬픔/분노/당황/혐오/중립/행복)"
    device: str = DEVICE
    model_dir: Path = MODEL_DIR
    state_dict_path: Path = PT_PATH
    tokenizer_dir: Path = TOKENIZER_DIR
    inference: InferencePolicy = field(default_factory=InferencePolicy)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["model_dir"] = str(self.model_dir)
        d["state_dict_path"] = str(self.state_dict_path)
        d["tokenizer_dir"] = str(self.tokenizer_dir)
        return d

CFG = ModelConfig()

# ==========================================================
# 로더 함수
# ==========================================================
def load_tokenizer(tokenizer_dir: Path | str = CFG.tokenizer_dir) -> KoBertTokenizer:
    """KoBERT 토크나이저 로드"""
    return KoBertTokenizer.from_pretrained(str(tokenizer_dir))

def build_model_from_pt(
    state_dict_path: Path | str = CFG.state_dict_path,
    device: Optional[str] = None,
):
    """pytorch_model.pt + 내장 config로 모델 복원"""
    cfg = make_hf_config()
    model = AutoModelForSequenceClassification.from_config(cfg)
    sd = torch.load(str(state_dict_path), map_location="cpu")
    model.load_state_dict(sd, strict=False)
    model.to(device or CFG.device)
    model.eval()
    return model

# ==========================================================
# 간단 추론 유틸
# ==========================================================
@torch.inference_mode()
def predict(texts: List[str]) -> List[str]:
    """
    단일 혹은 다중 텍스트에 대한 감정 예측
    return: 예측된 감정 문자열 리스트
    """
    tokenizer = load_tokenizer()
    model = build_model_from_pt()

    if isinstance(texts, str):
        texts = [texts]

    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=CFG.inference.max_len,
    ).to(model.device)

    logits = model(**enc).logits
    probs = torch.softmax(logits, dim=-1)
    preds = probs.argmax(dim=-1).tolist()

    return [ID2LABEL[i] for i in preds]
