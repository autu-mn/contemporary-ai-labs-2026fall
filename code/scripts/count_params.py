"""参数量统计与对齐：对每个 RNN 变体搜索隐藏维度，使总参数最接近目标预算（默认取 T0 的参数量）。

python code/scripts/count_params.py            # 打印所有配置的参数分解
python code/scripts/count_params.py --search   # 为 RNN 变体搜索宽度
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seq2seq.models import build_model  # noqa: E402
from seq2seq.utils import CODE_DIR, count_parameters  # noqa: E402


def breakdown(model):
    groups = {}
    for name, p in model.named_parameters():
        key = name.split(".")[0]
        groups[key] = groups.get(key, 0) + p.numel()
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=8000)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--target", type=float, default=None, help="目标总参数（M）")
    args = ap.parse_args()

    t0 = build_model({"type": "transformer_torch"}, args.vocab)
    target = args.target * 1e6 if args.target else count_parameters(t0)["total"]
    print(f"budget = {target/1e6:.3f}M (T0 nn.Transformer d256 3+3 layers)")

    for cfg_path in sorted((CODE_DIR / "configs").glob("*.yaml")):
        cfg = yaml.safe_load(cfg_path.read_text())
        m = build_model(cfg["model"], args.vocab)
        c = count_parameters(m)
        print(f"{cfg_path.stem:28s} total={c['total']/1e6:6.3f}M non-emb={c['non_embedding']/1e6:6.3f}M "
              f"diff={100*(c['total']-target)/target:+5.1f}%  {breakdown(m)}")

    if args.search:
        print("\n--- RNN width search (dec_hidden = 2 * enc_hidden) ---")
        for cell in ("lstm", "gru"):
            for attn in ("none", "bahdanau", "luong"):
                for layers in (1, 2):
                    def n_params(h):
                        cfg = {"type": "rnn", "cell": cell, "attention": attn, "enc_hidden": h,
                               "dec_hidden": 2 * h, "num_layers": layers}
                        return count_parameters(build_model(cfg, args.vocab))["total"]

                    lo, hi = 8, 128  # 以 8 为步长二分（参数量随宽度单调增加）
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if n_params(mid * 8) < target:
                            lo = mid + 1
                        else:
                            hi = mid
                    best = min(((h, n_params(h)) for h in (8 * lo - 8, 8 * lo)), key=lambda x: abs(x[1] - target))
                    print(f"{cell:4s} attn={attn:8s} layers={layers}: enc={best[0]} dec={2*best[0]} "
                          f"total={best[1]/1e6:.3f}M ({100*(best[1]-target)/target:+.1f}%)")


if __name__ == "__main__":
    main()
