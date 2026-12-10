"""python code/scripts/train.py --config code/configs/R1_gru_bahdanau.yaml --seed 42 [--set train.lr=5e-4 ...]"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seq2seq.trainer import train  # noqa: E402
from seq2seq.utils import OUTPUT_DIR  # noqa: E402


def apply_overrides(cfg: dict, items):
    for item in items or []:
        key, val = item.split("=", 1)
        node = cfg
        *path, last = key.split(".")
        for p in path:
            node = node.setdefault(p, {})
        v = yaml.safe_load(val)
        if isinstance(v, str):  # YAML 1.1 不把 "3e-4" 识别为浮点数
            try:
                v = float(v)
            except ValueError:
                pass
        node[last] = v
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default=None, help="实验编号，默认取配置文件中的 name")
    ap.add_argument("--set", nargs="*", help="覆盖配置项，如 train.lr=5e-4")
    ap.add_argument("--out-root", type=Path, default=OUTPUT_DIR)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg = apply_overrides(cfg, args.set)
    if args.name:
        cfg["name"] = args.name
    out = args.out_root / f"{cfg['name']}_{args.seed}"
    if (out / "train_summary.json").exists():
        print(f"skip {out} (already finished)")
        return
    train(cfg, out, args.seed)


if __name__ == "__main__":
    main()
