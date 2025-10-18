# emergency_classfication_model/parameter.py
# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Any, Optional
import torch

# 경로/디바이스
THIS_DIR: Path = Path(__file__).resolve().parent        # .../emergency_classfication_model/
PROJECT_ROOT: Path = THIS_DIR.parents[1]
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

# 집계/추론 정책
@dataclass
class AggregatePolicy:
    rule: str = "p90_max"
    p: int = 90
    w_p: float = 0.7
    w_max: float = 0.3

@dataclass
class InferencePolicy:
    normalize: str = "ko"
    max_len: int = 96
    stride: int = 32
    aggregate: AggregatePolicy = field(default_factory=AggregatePolicy)
    thresholds: Dict[str, float] = field(default_factory=lambda: {"emergency": 0.66})

@dataclass
class ModelConfig:
    key: str
    description: str
    base_ckpt: str = "klue/roberta-base"
    bundle_pt: Path = THIS_DIR / "model.pt"       # 같은 폴더의 model.pt (또는 실제 파일명으로 변경)
    tokenizer_dir: Optional[Path] = THIS_DIR      # <-- tokenizer.json이 여기 있다고 했으니 폴더로 지정
    inference: InferencePolicy = field(default_factory=InferencePolicy)
    device: str = DEVICE
    metric_for_best: str = "ap"
    greater_is_better: bool = True

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["bundle_pt"] = str(self.bundle_pt)
        d["tokenizer_dir"] = str(self.tokenizer_dir) if self.tokenizer_dir else None
        return d

# 레지스트리
_EMERGENCY = ModelConfig(
    key="emergency",
    description="응급(긴급) 이진 분류",
)

_REGISTRY: Dict[str, ModelConfig] = {
    _EMERGENCY.key: _EMERGENCY,
}

def get_model_config(key: str) -> ModelConfig:
    k = key.lower()
    if k not in _REGISTRY:
        raise KeyError(f"Unknown model key: {key}. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[k]

def list_models() -> Dict[str, Dict[str, Any]]:
    return {k: v.to_dict() for k, v in _REGISTRY.items()}
