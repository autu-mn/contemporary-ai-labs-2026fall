"""在 valid / test 上解码并计算全部指标。

python code/scripts/evaluate.py --run outputs/T0_42 --split test --beam 5 --alpha 0.6 [--ckpt avg.pt]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seq2seq.data import load_encoded, load_split, make_loader  # noqa: E402
from seq2seq.decoding import beam_search  # noqa: E402
from seq2seq.metrics import bert_score_f1, evaluate_all  # noqa: E402
from seq2seq.models import build_model  # noqa: E402
from seq2seq.tokenizer import Tokenizer  # noqa: E402
from seq2seq.utils import ARTIFACT_DIR, DATA_DIR, load_json, save_json  # noqa: E402


def load_run(run: Path, ckpt: str = "best.pt", device="cuda"):
    meta = load_json(run / "config.json")
    cfg = meta["config"]
    art = ARTIFACT_DIR / cfg["data"].get("artifact", "spm8000")
    tok = Tokenizer(art / "spm.model")
    model = build_model(cfg["model"], tok.vocab_size).to(device)
    model.load_state_dict(torch.load(run / ckpt, map_location=device))
    model.eval()
    return cfg, tok, model, art


def translate(model, tok, ds, beam, alpha, device, batch_size=128):
    loader = make_loader(ds, batch_size, shuffle=False)
    hyps = [None] * len(ds)
    torch.cuda.synchronize()
    t0 = time.time()
    for batch in loader:
        out = beam_search(model, batch["src"].to(device), batch["src_len"].to(device), beam=beam, alpha=alpha)
        for i, h in zip(batch["idx"].tolist(), out):
            hyps[i] = tok.decode(h)
    torch.cuda.synchronize()
    return hyps, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    device = "cuda"
    cfg, tok, model, art = load_run(args.run, args.ckpt, device)
    src_lang, tgt_lang = cfg["data"]["src"], cfg["data"]["tgt"]
    ds = load_encoded(art, args.split, src_lang, tgt_lang)
    rows = load_split(DATA_DIR, args.split)
    refs = [r[tgt_lang] for r in rows]
    hyps, dt = translate(model, tok, ds, args.beam, args.alpha, device)
    metrics = evaluate_all(hyps, refs, with_bertscore=False)
    per_sent_bs = None
    if not args.no_bertscore:
        metrics["bertscore_f1"], per_sent_bs = bert_score_f1(hyps, refs, return_all=True)
    metrics.update({"decode_time": dt, "sent_per_sec": len(hyps) / dt, "beam": args.beam,
                    "alpha": args.alpha, "ckpt": args.ckpt, "split": args.split})
    tag = args.tag or f"{args.split}_b{args.beam}_a{args.alpha}_{Path(args.ckpt).stem}"
    save_json(metrics, args.run / "eval" / f"{tag}.json")
    with open(args.run / "eval" / f"{tag}.pred.jsonl", "w", encoding="utf-8") as f:
        for i, (r, h) in enumerate(zip(rows, hyps)):
            rec = {"src": r[src_lang], "ref": r[tgt_lang], "hyp": h}
            if per_sent_bs is not None:
                rec["bertscore_f1"] = per_sent_bs[i]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
