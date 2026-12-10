"""贪心解码与 beam search。模型需提供 start / step / select_enc / select_state 四个接口。"""
from typing import List

import torch
import torch.nn.functional as F

from .tokenizer import BOS_ID, EOS_ID, PAD_ID


def length_penalty(length: int, alpha: float) -> float:
    """GNMT 长度惩罚 (Wu et al., 2016)：lp = ((5 + |Y|) / 6) ^ alpha。"""
    return ((5.0 + length) / 6.0) ** alpha


def _strip(seq: List[int]) -> List[int]:
    out = []
    for t in seq:
        if t == EOS_ID:
            break
        if t != PAD_ID:
            out.append(t)
    return out


@torch.no_grad()
def greedy_decode(model, src, src_len, max_extra: int = 50, record: bool = False):
    """返回每句的 token 列表；record=True 时额外返回每步注意力和所选 token 的概率。"""
    enc, dstate = model.start(src, src_len)
    B = src.size(0)
    y = torch.full((B,), BOS_ID, dtype=torch.long, device=src.device)
    finished = torch.zeros(B, dtype=torch.bool, device=src.device)
    steps, attns, probs = [], [], []
    for _ in range(int(src_len.max()) + max_extra):
        logits, dstate, a = model.step(enc, dstate, y)
        p = F.softmax(logits.float(), -1)
        nxt = p.argmax(-1)
        nxt = nxt.masked_fill(finished, PAD_ID)
        steps.append(nxt)
        if record:
            attns.append(a)
            probs.append(p)
        finished |= nxt.eq(EOS_ID)
        y = nxt
        if bool(finished.all()):
            break
    seqs = torch.stack(steps, 1).tolist()
    hyps = [_strip(s) for s in seqs]
    if not record:
        return hyps
    attn = torch.stack(attns, 1) if attns[0] is not None else None  # (B, T, S)
    return hyps, {"attn": attn, "probs": torch.stack(probs, 1)}  # probs (B, T, V)


@torch.no_grad()
def beam_search(model, src, src_len, beam: int = 5, alpha: float = 0.6, max_extra: int = 50):
    """批量 beam search。每步从 K 个活跃假设扩展出 2K 个候选：遇到 EOS 的进入完成列表
    （按长度惩罚归一化后的分数排序），其余取前 K 个继续扩展；某句攒满 K 个完成假设即停止。"""
    if beam == 1:
        return greedy_decode(model, src, src_len, max_extra)
    B, K, dev = src.size(0), beam, src.device
    enc, dstate = model.start(src, src_len)
    rep = torch.arange(B, device=dev).repeat_interleave(K)
    enc, dstate = model.select_enc(enc, rep), model.select_state(dstate, rep)
    scores = torch.full((B, K), float("-inf"), device=dev)
    scores[:, 0] = 0.0
    hyps = torch.zeros(B * K, 0, dtype=torch.long, device=dev)
    y = torch.full((B * K,), BOS_ID, dtype=torch.long, device=dev)
    finalized = [[] for _ in range(B)]
    done = [False] * B
    max_len = int(src_len.max()) + max_extra
    for t in range(max_len):
        logits, dstate, _ = model.step(enc, dstate, y)
        logp = F.log_softmax(logits.float(), -1)
        V = logp.size(-1)
        cand = (scores.view(-1, 1) + logp).view(B, K * V)
        top_s, top_i = cand.topk(2 * K, dim=-1)
        top_beam, top_tok = (top_i // V).tolist(), (top_i % V).tolist()
        top_s = top_s.tolist()
        sel, new_tok, new_s = [], [], []
        for b in range(B):
            keep = []
            if not done[b]:
                for s, kb, tok in zip(top_s[b], top_beam[b], top_tok[b]):
                    if s == float("-inf"):
                        break
                    if tok == EOS_ID:
                        if len(finalized[b]) < K:
                            finalized[b].append((s / length_penalty(t + 1, alpha), b * K + kb))
                    else:
                        keep.append((s, kb, tok))
                    if len(keep) == K:
                        break
                # 完成列表里的序列需要现在就取出，后面 hyps 会被重排
                finalized[b] = [(sc, (h if isinstance(h, list) else hyps[h].tolist())) for sc, h in finalized[b]]
                if len(finalized[b]) >= K or not keep:
                    done[b] = True
            while len(keep) < K:
                keep.append((float("-inf"), 0, PAD_ID))
            for s, kb, tok in keep:
                sel.append(b * K + kb)
                new_tok.append(tok)
                new_s.append(s)
        if all(done):
            break
        sel = torch.tensor(sel, device=dev)
        y = torch.tensor(new_tok, device=dev)
        hyps = torch.cat([hyps.index_select(0, sel), y.unsqueeze(1)], 1)
        dstate = model.select_state(dstate, sel)
        scores = torch.tensor(new_s, device=dev).view(B, K)
    out = []
    flat_scores = scores.view(-1).tolist()
    for b in range(B):
        cands = list(finalized[b])
        if len(cands) < K:
            for k in range(K):
                s = flat_scores[b * K + k]
                if s != float("-inf"):
                    cands.append((s / length_penalty(hyps.size(1), alpha), hyps[b * K + k].tolist()))
        best = max(cands, key=lambda x: x[0])[1] if cands else []
        out.append(_strip(best))
    return out
