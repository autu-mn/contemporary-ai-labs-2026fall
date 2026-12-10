import json
import os
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
DATA_DIR = ROOT / "data" / "multi30k"
ARTIFACT_DIR = ROOT / "artifacts"
OUTPUT_DIR = ROOT / "outputs"
BERTSCORE_MODEL_DIR = ROOT / "models" / "deberta-large-mnli"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def count_parameters(model: torch.nn.Module) -> dict:
    """总参数与非嵌入参数。共享嵌入矩阵只算一次（parameters() 本身去重）。"""
    total = sum(p.numel() for p in model.parameters())
    emb = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Embedding))
    return {"total": total, "embedding": emb, "non_embedding": total - emb}


def environment_info() -> dict:
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "host": platform.node(),
    }
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        info["git_commit"] = None
    return info


def setup_bertscore_cache() -> None:
    """把本地下载的 DeBERTa 组织成 HF 缓存结构并开启离线模式，
    使 bert_score 能直接用 model_type="microsoft/deberta-large-mnli" 加载。"""
    hf_home = ROOT / "models" / "hf_home"
    repo = hf_home / "hub" / "models--microsoft--deberta-large-mnli"
    snapshot = repo / "snapshots" / "local"
    if BERTSCORE_MODEL_DIR.exists() and not (snapshot / "config.json").exists():
        snapshot.mkdir(parents=True, exist_ok=True)
        (repo / "refs").mkdir(parents=True, exist_ok=True)
        (repo / "refs" / "main").write_text("local")
        for f in BERTSCORE_MODEL_DIR.iterdir():
            if f.is_file():
                link = snapshot / f.name
                if not link.exists():
                    link.symlink_to(f.resolve())
    if (snapshot / "config.json").exists():
        os.environ["HF_HOME"] = str(hf_home)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
