"""记录贪心解码过程中的注意力与逐步概率，用于热力图、注意力熵和生成过程可视化。

python code/scripts/probe.py --run outputs/R1_gru_42 --split test
输出 <run>/eval/probe_<split>.pt：每句的 src/hyp 子词、注意力矩阵 (T, S)、每步 top-5 候选及概率，
以及全体句子的平均注意力熵；自实现 Transformer 额外保存逐层逐头的交叉注意力。
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seq2seq.data import load_encoded, make_loader  # noqa: E402
from seq2seq.decoding import greedy_decode  # noqa: E402
from seq2seq.models import CustomTransformer  # noqa: E402

from evaluate import load_run  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--keep", type=int, default=1000, help="保存完整注意力矩阵的句子数")
    ap.add_argument("--ckpt", default="best.pt")
    args = ap.parse_args()
    cfg, tok, model, art = load_run(args.run, args.ckpt)
    ds = load_encoded(art, args.split, cfg["data"]["src"], cfg["data"]["tgt"])
    loader = make_loader(ds, 64, shuffle=False)
    records = [None] * len(ds)
    entropies = []
    for batch in loader:
        src, sl = batch["src"].cuda(), batch["src_len"].cuda()
        hyps, info = greedy_decode(model, src, sl, record=True)
        attn, probs = info["attn"], info["probs"]
        top_p, top_i = probs.topk(5, dim=-1)
        for b, i in enumerate(batch["idx"].tolist()):
            S, T = int(sl[b]), len(hyps[b]) + 1  # 含 EOS 那一步
            rec = {"src_pieces": [tok.id_to_piece(t) for t in ds.src[i]],
                   "hyp_pieces": [tok.id_to_piece(t) for t in hyps[b]] + ["</s>"],
                   "top_i": top_i[b, :T].cpu(), "top_p": top_p[b, :T].cpu()}
            if attn is not None:
                a = attn[b, :T, :S].float().cpu()
                ent = -(a.clamp_min(1e-12) * a.clamp_min(1e-12).log()).sum(-1)
                entropies.append(ent.mean().item())
                if i < args.keep:
                    rec["attn"] = a
            records[i] = rec
    # 自实现 Transformer：对前若干句额外保存逐层逐头交叉注意力（teacher forcing 于自身译文上）
    if isinstance(model, CustomTransformer):
        for i in range(min(50, len(ds))):
            src = torch.tensor([ds.src[i]]).cuda()
            hyp_ids = [tok.sp.piece_to_id(p) for p in records[i]["hyp_pieces"][:-1]]
            tgt_in = torch.tensor([[2] + hyp_ids]).cuda()
            model(src, torch.tensor([src.size(1)]).cuda(), tgt_in, return_attn=True)
            records[i]["layer_head_attn"] = torch.stack([a[0] for a in model.cross_attns]).cpu()  # (L,h,T,S)
    out = {"records": records, "mean_entropy": (sum(entropies) / len(entropies)) if entropies else None}
    (args.run / "eval").mkdir(exist_ok=True)
    torch.save(out, args.run / "eval" / f"probe_{args.split}.pt")
    print(args.run.name, "mean attention entropy:", out["mean_entropy"])


if __name__ == "__main__":
    main()
