"""训练循环：逐 epoch 记录 loss / 验证 BLEU-4 / 耗时 / 吞吐 / 显存，逐 step 记录裁剪前梯度范数；
按验证集 BLEU-4（贪心解码）早停并保存最优 checkpoint，同时保存最优点附近若干 epoch 的平均权重。"""
import copy
import csv
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import load_encoded, load_split, make_loader
from .decoding import greedy_decode
from .metrics import bleu_scores
from .models import build_model
from .tokenizer import PAD_ID, Tokenizer
from .utils import ARTIFACT_DIR, DATA_DIR, count_parameters, environment_info, save_json, set_seed


def make_lr_lambda(kind: str, warmup: int):
    if kind == "noam":  # 线性 warmup 后按 1/sqrt(step) 衰减，峰值为 cfg.lr
        return lambda s: min((s + 1) / warmup, math.sqrt(warmup / (s + 1)))
    if kind == "warmup_constant":
        return lambda s: min((s + 1) / warmup, 1.0)
    return lambda s: 1.0


def decode_split(model, loader, tok, device, refs=None):
    model.eval()
    hyps = [None] * len(loader.dataset)
    for batch in loader:
        out = greedy_decode(model, batch["src"].to(device), batch["src_len"].to(device))
        for i, h in zip(batch["idx"].tolist(), out):
            hyps[i] = tok.decode(h)
    return hyps


@torch.no_grad()
def eval_loss(model, loader, device):
    model.eval()
    tot, n = 0.0, 0
    for batch in loader:
        src, tgt = batch["src"].to(device), batch["tgt"].to(device)
        logits = model(src, batch["src_len"].to(device), tgt[:, :-1])
        gold = tgt[:, 1:]
        tot += F.cross_entropy(logits.reshape(-1, logits.size(-1)), gold.reshape(-1),
                               ignore_index=PAD_ID, reduction="sum").item()
        n += gold.ne(PAD_ID).sum().item()
    return tot / n


def train(cfg: dict, out_dir: Path, seed: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tc, dc = cfg["train"], cfg["data"]

    art = ARTIFACT_DIR / dc.get("artifact", "spm8000")
    tok = Tokenizer(art / "spm.model")
    train_ds = load_encoded(art, "train", dc["src"], dc["tgt"])
    val_ds = load_encoded(art, "valid", dc["src"], dc["tgt"])
    if tc.get("subset"):  # 小样本过拟合自检：训练与验证都用同一小子集
        n = tc["subset"]
        train_ds.src, train_ds.tgt = train_ds.src[:n], train_ds.tgt[:n]
        val_ds = copy.copy(train_ds)
        val_refs = [tok.decode(t) for t in val_ds.tgt]
    else:
        val_refs = [r[dc["tgt"]] for r in load_split(DATA_DIR, "valid")]
    train_loader = make_loader(train_ds, tc["batch_size"], shuffle=True, seed=seed)
    val_loader = make_loader(val_ds, 256, shuffle=False)

    model = build_model(cfg["model"], tok.vocab_size).to(device)
    params = count_parameters(model)
    save_json({"config": cfg, "seed": seed, "params": params}, out_dir / "config.json")
    save_json(environment_info(), out_dir / "environment.json")
    print(f"[{cfg['name']}] params total={params['total']/1e6:.3f}M non-emb={params['non_embedding']/1e6:.3f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], betas=tuple(tc.get("betas", (0.9, 0.999))),
                            weight_decay=tc.get("weight_decay", 0.0))
    sched_kind = tc.get("scheduler", "plateau")
    step_sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(sched_kind, tc.get("warmup", 1)))
    plateau = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
               if sched_kind == "plateau" else None)
    ls = tc.get("label_smoothing", 0.0)
    clip = tc.get("clip", 1.0)

    history, grad_norms, step_losses = [], [], []
    best_bleu, best_epoch, bad, wall, diverged = -1.0, 0, 0, 0.0, False
    recent = deque(maxlen=tc.get("avg_last", 5))
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None

    for epoch in range(1, tc["max_epochs"] + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        tot_loss = tot_nll = 0.0
        n_tok = 0
        for batch in train_loader:
            src, tgt = batch["src"].to(device), batch["tgt"].to(device)
            logits = model(src, batch["src_len"].to(device), tgt[:, :-1])
            flat, gold = logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)
            loss = F.cross_entropy(flat, gold, ignore_index=PAD_ID, label_smoothing=ls)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip > 0 else float("inf"))
            opt.step()
            step_sched.step()
            ntok = int(gold.ne(PAD_ID).sum())
            with torch.no_grad():
                nll = F.cross_entropy(flat, gold, ignore_index=PAD_ID).item() if ls > 0 else loss.item()
            if not math.isfinite(loss.item()):
                diverged = True
                break
            tot_loss += loss.item() * ntok
            tot_nll += nll * ntok
            n_tok += ntok
            grad_norms.append(float(gn))
            step_losses.append(loss.item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_time = time.time() - t0
        wall += ep_time
        if diverged:
            print(f"[{cfg['name']}] diverged at epoch {epoch}")
            break

        val_nll = eval_loss(model, val_loader, device)
        tv = time.time()
        hyps = decode_split(model, val_loader, tok, device)
        val_decode_time = time.time() - tv
        bleu = bleu_scores(hyps, val_refs)
        recent.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        gn_ep = np.array(grad_norms[-len(train_loader):])
        row = {
            "epoch": epoch, "train_loss": tot_loss / n_tok, "train_nll": tot_nll / n_tok,
            "val_loss": val_nll, "val_ppl": math.exp(min(val_nll, 50)),
            "val_bleu1": bleu["bleu1"], "val_bleu4": bleu["bleu4"],
            "lr": opt.param_groups[0]["lr"], "epoch_time": ep_time, "wall_time": wall,
            "tokens_per_sec": n_tok / ep_time, "val_decode_time": val_decode_time,
            "peak_mem_mb": (torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0,
            "grad_norm_mean": float(gn_ep.mean()), "grad_norm_max": float(gn_ep.max()),
            "clip_frac": float((gn_ep > clip).mean()) if clip > 0 else 0.0,
        }
        history.append(row)
        print(f"[{cfg['name']}|{seed}] ep{epoch:02d} loss={row['train_loss']:.3f} val_loss={val_nll:.3f} "
              f"val_bleu4={bleu['bleu4']:.2f} lr={row['lr']:.2e} {ep_time:.1f}s", flush=True)
        with open(out_dir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(history)

        if bleu["bleu4"] > best_bleu:
            best_bleu, best_epoch, bad = bleu["bleu4"], epoch, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
            avg = {k: sum(sd[k].float() for sd in recent) / len(recent) for k in recent[0]}
            torch.save({k: avg[k].to(recent[-1][k].dtype) for k in avg}, out_dir / "avg.pt")
        else:
            bad += 1
        if plateau is not None:
            plateau.step(bleu["bleu4"])
        if bad >= tc.get("patience", 5):
            break

    np.save(out_dir / "grad_norms.npy", np.array(grad_norms, dtype=np.float32))
    np.save(out_dir / "step_losses.npy", np.array(step_losses, dtype=np.float32))
    summary = {
        "name": cfg["name"], "seed": seed, "params": params, "best_epoch": best_epoch,
        "best_val_bleu4": best_bleu, "epochs_run": len(history), "diverged": diverged,
        "train_time_total": wall,
        "train_time_to_best": history[best_epoch - 1]["wall_time"] if best_epoch else None,
        "epoch_time_mean": float(np.mean([h["epoch_time"] for h in history])) if history else None,
        "tokens_per_sec_mean": float(np.mean([h["tokens_per_sec"] for h in history])) if history else None,
        "peak_mem_mb": history[-1]["peak_mem_mb"] if history else None,
    }
    save_json(summary, out_dir / "train_summary.json")
    return summary
