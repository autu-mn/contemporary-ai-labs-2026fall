"""生成解码相关的任务列表。

python code/scripts/decode_jobs.py grid  > code/jobs/stage5_valid_grid.txt   # 验证集 beam×α×ckpt 网格（seed 42）
python code/scripts/decode_jobs.py test  > code/jobs/stage6_test.txt         # 按验证集选出的解码设置，在测试集上一次性评估
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
BEAMS, ALPHAS, CKPTS = (1, 3, 5, 10), (0.0, 0.6, 1.0), ("best.pt", "avg.pt")
SEEDS = (42, 43, 44)


def finals():
    return {k: v["final"] for k, v in json.loads((OUT / "final_spec.json").read_text()).items()}


def grid():
    for key, name in finals().items():
        for ck in CKPTS:
            for b in BEAMS:
                for a in (ALPHAS if b > 1 else (0.0,)):
                    print(f"code/scripts/evaluate.py --run outputs/{name}_42 --split valid --beam {b} --alpha {a} --ckpt {ck} --no-bertscore")


def choose():
    choice = {}
    for key, name in finals().items():
        best = None
        for f in (OUT / f"{name}_42" / "eval").glob("valid_b*.json"):
            e = json.loads(f.read_text())
            if best is None or e["bleu4"] > best["bleu4"]:
                best = e
        choice[key] = {"run": name, "beam": best["beam"], "alpha": best["alpha"], "ckpt": best["ckpt"], "val_bleu4": best["bleu4"]}
    (OUT / "decode_choice.json").write_text(json.dumps(choice, indent=2))
    return choice


def test():
    for key, c in choose().items():
        for s in SEEDS:
            run = f"outputs/{c['run']}_{s}"
            print(f"code/scripts/evaluate.py --run {run} --split test --beam 1 --alpha 0.0 --tag test_greedy")
            print(f"code/scripts/evaluate.py --run {run} --split test --beam {c['beam']} --alpha {c['alpha']} --ckpt {c['ckpt']} --tag test_final")
        print(f"code/scripts/probe.py --run outputs/{c['run']}_42 --split test --ckpt {c['ckpt']}")


if __name__ == "__main__":
    {"grid": grid, "test": test}[sys.argv[1]]()
