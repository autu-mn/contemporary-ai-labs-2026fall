"""汇总全部实验结果，生成报告用的图（outputs/figures）与表（outputs/tables）。

python code/scripts/analyze.py            # 生成全部
python code/scripts/analyze.py --only fig2 fig5
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seq2seq.metrics import bleu_scores, tokenize  # noqa: E402
from seq2seq.utils import ARTIFACT_DIR, OUTPUT_DIR, load_json, save_json  # noqa: E402

plt.rcParams.update({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"], "font.size": 9,
                     "axes.unicode_minus": False, "figure.dpi": 150, "savefig.bbox": "tight"})
FIG, TAB = OUTPUT_DIR / "figures", OUTPUT_DIR / "tables"
SEEDS = (42, 43, 44)
COLORS = {"R0": "#7f7f7f", "R1": "#1f77b4", "R2": "#2ca02c", "T0": "#d62728", "T1": "#ff7f0e"}
LABEL = {"R0": "R0 RNN", "R1": "R1 RNN+Bahdanau", "R2": "R2 RNN+Luong", "T0": "T0 nn.Transformer",
         "T1": "T1 自实现 Transformer"}
SPEC = {}  # 由 outputs/final_spec.json 提供：{"R0": {"baseline": "R0_gru", "final": "F_R0"}, ...}


def run_dir(name, seed=42, root=OUTPUT_DIR):
    return root / f"{name}_{seed}"


def hist(name, seed=42, root=OUTPUT_DIR):
    p = run_dir(name, seed, root) / "history.csv"
    return pd.read_csv(p) if p.exists() else None


def summary(name, seed=42, root=OUTPUT_DIR):
    p = run_dir(name, seed, root) / "train_summary.json"
    return load_json(p) if p.exists() else None


def seeds_of(name, root=OUTPUT_DIR):
    return [s for s in SEEDS if (run_dir(name, s, root) / "train_summary.json").exists()]


def mean_curve(name, col, root=OUTPUT_DIR, x="epoch"):
    hs = [hist(name, s, root) for s in seeds_of(name, root)]
    hs = [h for h in hs if h is not None]
    n = min(len(h) for h in hs)
    ys = np.stack([h[col].values[:n] for h in hs])
    xs = np.stack([h[x].values[:n] for h in hs]).mean(0)
    return xs, ys.mean(0), ys.std(0)


def band(ax, name, col, key, root=OUTPUT_DIR, x="epoch", ls="-", label=None):
    xs, m, s = mean_curve(name, col, root, x)
    ax.plot(xs, m, ls, color=COLORS[key], label=label or LABEL[key], lw=1.3)
    ax.fill_between(xs, m - s, m + s, color=COLORS[key], alpha=0.15)


def ms(vals, fmt="{:.2f}"):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return fmt.format(vals[0])
    return (fmt + " ± " + fmt).format(np.mean(vals), np.std(vals))


def write_md(df: pd.DataFrame, name: str):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    df.to_csv(TAB / f"{name}.csv", index=False)


def load_eval(name, seed, tag):
    p = run_dir(name, seed) / "eval" / f"{tag}.json"
    return load_json(p) if p.exists() else None


def load_pred(name, seed, tag):
    p = run_dir(name, seed) / "eval" / f"{tag}.pred.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else None


# ---------------------------------------------------------------- 第 2 章 数据
def fig1_data():
    st = {v: load_json(ARTIFACT_DIR / f"spm{v}" / "data_stats.json") for v in (4000, 8000, 16000)}
    s8 = st[8000]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
    for lang, c in (("de", "#d62728"), ("en", "#1f77b4")):
        h = np.array(s8["train"][lang]["word_len_hist"], dtype=float)
        axes[0].bar(np.arange(len(h)) + (0.2 if lang == "en" else -0.2), h / h.sum(), width=0.4, color=c, label=lang)
    axes[0].set_xlabel("句长（词）"); axes[0].set_ylabel("比例"); axes[0].legend(); axes[0].set_title("(a) 训练集句长分布")
    for b in (8, 12, 16):
        axes[0].axvline(b + 0.5, color="k", lw=0.6, ls=":")
    rows = []
    for v, s in st.items():
        emb = v * 256
        rows.append({"词表": v, "德语 子词/词": s["valid"]["de"]["subwords_per_word"],
                     "英语 子词/词": s["valid"]["en"]["subwords_per_word"],
                     "验证集英语平均子词数": s["valid"]["en"]["subwords_mean"],
                     "嵌入参数(M)": emb / 1e6, "嵌入占 7.6M 预算": emb / 7.587e6})
    df = pd.DataFrame(rows)
    axes[1].plot(df["词表"], df["嵌入占 7.6M 预算"] * 100, "o-", label="嵌入参数占比 (%)")
    ax2 = axes[1].twinx()
    ax2.plot(df["词表"], df["德语 子词/词"], "s--", color="#d62728", label="德语 子词/词")
    axes[1].set_xscale("log", base=2); axes[1].set_xticks([4000, 8000, 16000]); axes[1].set_xticklabels(["4k", "8k", "16k"])
    axes[1].set_ylabel("嵌入占比 (%)"); ax2.set_ylabel("德语 子词/词")
    axes[1].set_title("(b) 词表大小的权衡")
    h1, l1 = axes[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, fontsize=7, loc="center right")
    fig.savefig(FIG / "fig1_data.png"); plt.close(fig)
    for key, base in (("T0", "T0"), ("R2", "R2_lstm")):
        vals = []
        for v in st:
            s = summary(base, 42) if v == 8000 else summary(f"vocab_{key}_{v}", 42, OUTPUT_DIR / "abl")
            vals.append(f"{s['best_val_bleu4']:.2f} ({s['params']['total']/1e6:.2f}M)" if s else "-")
        df[f"{key} 验证 BLEU-4 (总参数)"] = vals
    df["UNK率"] = [st[v]["valid"]["de"]["unk_rate"] for v in st]
    df.attrs["oov"] = (s8["valid"]["de"]["word_oov_rate"], s8["valid"]["en"]["word_oov_rate"])
    write_md(df.round(4), "tab_vocab")
    ex = s8["examples"][:3]
    (TAB / "tab_bpe_examples.md").write_text("\n".join(f"- {e['de']}\n  - {' '.join(e['de_pieces'])}" for e in ex),
                                             encoding="utf-8")


# ---------------------------------------------------------------- 参数表
def tab_params():
    rows = []
    for key, sp in SPEC.items():
        meta = load_json(run_dir(sp["final"], 42) / "config.json")
        m, p = meta["config"]["model"], meta["params"]
        if m["type"] == "rnn":
            arch = f"{m['cell'].upper()} 双向编码 {m['enc_hidden']}×2 / 解码 {m['dec_hidden']}，{m['num_layers']} 层，注意力={m['attention']}"
        else:
            arch = f"d={m['d_model']}，{m['nhead']} 头，FFN {m['dim_feedforward']}，{m['num_encoder_layers']}+{m['num_decoder_layers']} 层，{'Pre' if m['norm_first'] else 'Post'}-LN"
        rows.append({"模型": LABEL[key], "结构": arch, "总参数(M)": p["total"] / 1e6, "非嵌入参数(M)": p["non_embedding"] / 1e6})
    write_md(pd.DataFrame(rows).round(3), "tab_params")


# ---------------------------------------------------------------- 第 3 章 RNN 曲线
def fig2_rnn():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.2))
    for key in ("R0", "R1", "R2"):
        b = SPEC[key]["baseline"]
        band(axes[0], b, "train_nll", key, ls="--", label=None)
        band(axes[0], b, "val_loss", key)
        band(axes[1], b, "val_bleu4", key)
    axes[0].set_title("(a) 训练(虚线)/验证(实线) 损失"); axes[0].set_xlabel("epoch"); axes[0].set_ylim(1.0, 5)
    axes[1].set_title("(b) 验证 BLEU-4（贪心）"); axes[1].set_xlabel("epoch")
    h, l = axes[1].get_legend_handles_labels(); axes[1].legend(h, l, fontsize=7)
    # (c) LSTM vs GRU（seed 42..44, 验证 BLEU-4 最优值）
    rows = []
    for key in ("R0", "R1", "R2"):
        for cell in ("lstm", "gru"):
            name = f"{key}_{cell}"
            v = [summary(name, s)["best_val_bleu4"] for s in seeds_of(name)]
            t = [summary(name, s)["epoch_time_mean"] for s in seeds_of(name)]
            rows.append({"变体": key, "单元": cell.upper(), "val BLEU-4": ms(v), "每 epoch 训练秒数": ms(t, "{:.1f}"),
                         "_m": np.mean(v), "_s": np.std(v)})
    df = pd.DataFrame(rows)
    x = np.arange(3)
    for j, cell in enumerate(("LSTM", "GRU")):
        d = df[df["单元"] == cell]
        axes[2].bar(x + (j - 0.5) * 0.35, d["_m"], 0.35, yerr=d["_s"], label=cell, capsize=2)
    axes[2].set_xticks(x); axes[2].set_xticklabels(["R0", "R1", "R2"]); axes[2].set_ylim(15, 42)
    axes[2].set_title("(c) LSTM vs GRU（验证 BLEU-4）"); axes[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig2_rnn_curves.png"); plt.close(fig)
    write_md(df.drop(columns=["_m", "_s"]), "tab_lstm_gru")


# ---------------------------------------------------------------- 第 3 章 长度分桶 + 注意力热力图
BUCKETS = [(0, 8), (9, 12), (13, 16), (17, 99)]


def length_bucket_bleu(preds):
    out = []
    for lo, hi in BUCKETS:
        sel = [p for p in preds if lo <= len(p["src"].split()) <= hi]
        out.append((bleu_scores([p["hyp"] for p in sel], [p["ref"] for p in sel])["bleu4"], len(sel)))
    return out


def fig3_length(tag):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.5), gridspec_kw={"width_ratios": [1, 1.3]})
    rows = []
    for key in SPEC:
        name = SPEC[key]["final"]
        vals = []
        for s in seeds_of(name):
            pr = load_pred(name, s, tag)
            if pr:
                vals.append([b for b, _ in length_bucket_bleu(pr)])
        if not vals:
            continue
        v = np.array(vals)
        axes[0].errorbar(range(4), v.mean(0), yerr=v.std(0), marker="o", ms=3, capsize=2, color=COLORS[key], label=LABEL[key])
        counts = [n for _, n in length_bucket_bleu(load_pred(name, seeds_of(name)[0], tag))]
        rows.append({"模型": LABEL[key], **{f"{lo}-{hi if hi < 99 else '+'} 词 (n={n})": ms(v[:, i]) for i, ((lo, hi), n) in enumerate(zip(BUCKETS, counts))},
                     "最短桶-最长桶": f"{v[:, 0].mean() - v[:, 3].mean():.2f}"})
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels(["≤8", "9-12", "13-16", "≥17"])
    axes[0].set_xlabel("源句长度（词）"); axes[0].set_ylabel("测试集 BLEU-4"); axes[0].legend(fontsize=6.5)
    axes[0].set_title("(a) 按源句长度分桶")
    write_md(pd.DataFrame(rows), "tab_length_bucket")
    # (b) R2 (Luong) 注意力热力图；同一句的 R1 / T1 注意力见图 9
    pr = torch.load(run_dir(SPEC["R1"]["final"], 42) / "eval" / "probe_test.pt", weights_only=False)
    idx = pick_example(pr["records"])
    rec = torch.load(run_dir(SPEC["R2"]["final"], 42) / "eval" / "probe_test.pt", weights_only=False)["records"][idx]
    heat(axes[1], rec["attn"].numpy(), rec["src_pieces"], rec["hyp_pieces"], "(b) R2 Luong 注意力（测试集第 %d 句）" % idx)
    fig.tight_layout(); fig.savefig(FIG / "fig3_length_attention.png"); plt.close(fig)
    save_json({"example_idx": idx}, TAB / "fig3_meta.json")


def pick_example(records, lo=10, hi=16):
    """挑一句长度适中、含德语从句（动词后置）的句子用于注意力可视化。"""
    markers = (", der ", ", die ", ", das ", "während ", "weil ", "nachdem ")
    for i, r in enumerate(records[:50]):
        text = "".join(r["src_pieces"]).replace("▁", " ")
        if lo <= len(r["src_pieces"]) <= hi and any(m in text for m in markers) and r.get("attn") is not None:
            return i
    for i, r in enumerate(records):
        if lo <= len(r["src_pieces"]) <= hi and r.get("attn") is not None:
            return i
    return 0


def piece_label(s, limit=10):
    """长子词从中部断开，避免一个词把热力图的横轴撑开。"""
    s = s.replace("▁", "") or "_"
    if len(s) <= limit:
        return s
    cut = 6 if len(s) >= 12 else len(s) // 2
    return s[:cut] + "-\n" + s[cut:]


def heat(ax, a, xs, ys, title):
    ax.imshow(a, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([piece_label(x) for x in xs], rotation=90, ha="center", va="top", fontsize=5)
    for lab in ax.get_xticklabels():
        lab.set_linespacing(0.8)
    ax.set_yticks(range(len(ys)))
    ax.set_yticklabels([piece_label(y) for y in ys], fontsize=6)
    ax.set_title(title, fontsize=8)


# ---------------------------------------------------------------- 第 3 章 梯度范数
def fig4_grad():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.2))
    rows = []
    for key in ("R0", "R1", "R2", "T0"):
        name = SPEC[key]["final"]
        g = np.load(run_dir(name, 42) / "grad_norms.npy")
        k = 50
        sm = np.convolve(g, np.ones(k) / k, mode="valid")
        axes[0].plot(g, color=COLORS[key], alpha=0.15, lw=0.4)
        axes[0].plot(np.arange(len(sm)) + k // 2, sm, color=COLORS[key], lw=1.2, label=LABEL[key])
        h = hist(name, 42)
        axes[1].plot(h["epoch"], h["clip_frac"] * 100, "o-", ms=2.5, color=COLORS[key], label=LABEL[key])
        steps_per_epoch = len(g) // len(h)
        early, late = g[:steps_per_epoch], g[-steps_per_epoch:]
        rows.append({"模型": LABEL[key], "第1个epoch 均值": early.mean(), "第1个epoch 最大": early.max(),
                     "最后 epoch 均值": late.mean(), "最后 epoch 变异系数": late.std() / late.mean(),
                     "全程 >1 比例(%)": (g > 1).mean() * 100, "全程最大": g.max()})
    axes[0].axhline(1.0, color="k", ls=":", lw=0.8); axes[0].set_yscale("log")
    axes[0].set_xlabel("step"); axes[0].set_ylabel("裁剪前梯度 L2 范数"); axes[0].set_title("(a) 梯度范数（细线为原始值，粗线为 50 步滑动平均）")
    axes[0].legend(fontsize=6.5)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("触发裁剪的 step 比例 (%)"); axes[1].set_title("(b) 每 epoch 裁剪比例 (clip=1.0)")
    fig.tight_layout(); fig.savefig(FIG / "fig4_grad_norm.png"); plt.close(fig)
    write_md(pd.DataFrame(rows).round(3), "tab_grad_norm")


# ---------------------------------------------------------------- 第 4 章 Transformer
def fig5_transformer():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.2))
    for key in ("T0", "T1"):
        b = SPEC[key]["baseline"]
        band(axes[0], b, "val_loss", key)
        band(axes[1], b, "val_bleu4", key)
    axes[0].set_title("(a) 验证损失：T0 vs T1"); axes[0].set_xlabel("epoch"); axes[0].set_ylim(1.2, 3)
    axes[1].set_title("(b) 验证 BLEU-4：T0 vs T1"); axes[1].set_xlabel("epoch"); axes[1].legend(fontsize=7)
    root = OUTPUT_DIR / "abl"
    styles = [("warm_post", "Post-LN, warmup 1000", "#d62728", "-"), ("nowarm_post", "Post-LN, 无 warmup", "#d62728", "--"),
              ("warm_pre", "Pre-LN, warmup 1000", "#1f77b4", "-"), ("nowarm_pre", "Pre-LN, 无 warmup", "#1f77b4", "--")]
    rows = []
    for name, lab, c, ls in styles:
        h = hist(f"ln_{name}_lr2e-3", 42, root)
        if h is not None:
            axes[2].plot(h["epoch"], h["val_bleu4"], ls, color=c, lw=1.2, label=lab)
    for d in sorted(root.glob("ln_*_42")):
        s = load_json(d / "train_summary.json") if (d / "train_summary.json").exists() else None
        if s:
            h = pd.read_csv(d / "history.csv") if (d / "history.csv").exists() else None
            rows.append({"设置": d.name[3:-3], "最佳验证 BLEU-4": s["best_val_bleu4"], "最佳 epoch": s["best_epoch"],
                         "第1个epoch 验证 BLEU-4": h["val_bleu4"].iloc[0] if h is not None and len(h) else None,
                         "第1个epoch 最大梯度范数": h["grad_norm_max"].iloc[0] if h is not None and len(h) else None,
                         "末 epoch 训练损失": h["train_loss"].iloc[-1] if h is not None and len(h) else None})
    axes[2].set_title("(c) LN 位置 × warmup（T1, lr=2e-3）"); axes[2].set_xlabel("epoch"); axes[2].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "fig5_transformer.png"); plt.close(fig)
    if rows:
        write_md(pd.DataFrame(rows).round(2), "tab_ln_warmup")
    # T0/T1 一致性数字
    rows = []
    for key in ("T0", "T1"):
        b = SPEC[key]["baseline"]
        ss = [summary(b, s) for s in seeds_of(b)]
        rows.append({"模型": LABEL[key], "最佳验证 BLEU-4": ms([s["best_val_bleu4"] for s in ss]),
                     "最佳 epoch": ms([s["best_epoch"] for s in ss], "{:.1f}"),
                     "每 epoch 训练秒数": ms([s["epoch_time_mean"] for s in ss], "{:.1f}"),
                     "tokens/s": ms([s["tokens_per_sec_mean"] for s in ss], "{:.0f}"),
                     "峰值显存(MB)": ms([s["peak_mem_mb"] for s in ss], "{:.0f}")})
    write_md(pd.DataFrame(rows), "tab_t0_t1")


# ---------------------------------------------------------------- 第 5 章 训练对比
def fig6_compare():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.2))
    rows = []
    for key in ("R0", "R1", "R2", "T0", "T1"):
        name = SPEC[key]["final"]
        if key in ("R0", "R1", "R2", "T0"):
            band(axes[0], name, "val_loss", key)
            band(axes[1], name, "val_loss", key, x="wall_time")
            xs, tr, _ = mean_curve(name, "train_nll")
            _, va, _ = mean_curve(name, "val_loss")
            axes[2].plot(xs, va - tr, color=COLORS[key], label=LABEL[key], lw=1.2)
        ss = [summary(name, s) for s in seeds_of(name)]
        hs = [hist(name, s) for s in seeds_of(name)]
        thr = 2.0
        t_thr = [h.loc[h["val_loss"] <= thr, "wall_time"].min() for h in hs]
        e_thr = [h.loc[h["val_loss"] <= thr, "epoch"].min() for h in hs]
        greedy = [load_eval(name, s, "test_greedy") for s in seeds_of(name)]
        beam = [load_eval(name, s, "test_final") for s in seeds_of(name)]
        rows.append({"模型": LABEL[key], "总参数(M)": ss[0]["params"]["total"] / 1e6,
                     "每 epoch 训练秒数": ms([s["epoch_time_mean"] for s in ss], "{:.1f}"),
                     "训练 tokens/s": ms([s["tokens_per_sec_mean"] for s in ss], "{:.0f}"),
                     "峰值显存(MB)": ms([s["peak_mem_mb"] for s in ss], "{:.0f}"),
                     f"val loss≤{thr} 的 epoch": ms([e for e in e_thr if not math.isnan(e)], "{:.1f}"),
                     f"val loss≤{thr} 墙钟秒": ms([t for t in t_thr if not math.isnan(t)], "{:.0f}"),
                     "最佳 epoch": ms([s["best_epoch"] for s in ss], "{:.1f}"),
                     "到最佳的训练秒数": ms([s["train_time_to_best"] for s in ss], "{:.0f}"),
                     "贪心解码 句/秒": ms([g["sent_per_sec"] for g in greedy if g], "{:.0f}"),
                     "beam 解码 句/秒": ms([b["sent_per_sec"] for b in beam if b], "{:.0f}")})
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("验证损失"); axes[0].set_title("(a) 按 epoch"); axes[0].set_ylim(1.2, 4)
    axes[1].set_xlabel("训练墙钟时间 (s)"); axes[1].set_title("(b) 按墙钟时间"); axes[1].set_ylim(1.2, 4)
    axes[2].set_xlabel("epoch"); axes[2].set_title("(c) 验证损失 - 训练 NLL"); axes[2].axhline(0, color="k", lw=0.6)
    axes[0].legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(FIG / "fig6_train_compare.png"); plt.close(fig)
    write_md(pd.DataFrame(rows).round(3), "tab_train_compare")


# ---------------------------------------------------------------- 第 6 章 调参
def fig7_tuning():
    root = OUTPUT_DIR / "tune"
    rows = []
    for d in sorted(root.glob("*_42")):
        if not (d / "train_summary.json").exists():
            continue
        s = load_json(d / "train_summary.json")
        cfg = load_json(d / "config.json")["config"]
        model, factor, value = d.name[:-3].split("-", 2)
        rows.append({"run": d.name[:-3], "model": model, "factor": factor, "value": value if factor in ("lr", "dropout", "ls", "bs") else "",
                     "val_bleu4": s["best_val_bleu4"], "best_epoch": s["best_epoch"], "diverged": s["diverged"],
                     "lr": cfg["train"]["lr"], "dropout": cfg["model"]["dropout"],
                     "label_smoothing": cfg["train"]["label_smoothing"], "batch_size": cfg["train"]["batch_size"]})
    df = pd.DataFrame(rows)
    write_md(df.round(2), "tab_tuning_full")
    base_val = {"R0": {"lr": 1e-3, "dropout": 0.3, "ls": 0.0, "bs": 128},
                "R1": {"lr": 1e-3, "dropout": 0.3, "ls": 0.0, "bs": 128},
                "R2": {"lr": 1e-3, "dropout": 0.3, "ls": 0.0, "bs": 128},
                "T0": {"lr": 7e-4, "dropout": 0.1, "ls": 0.0, "bs": 128}}
    factors = [("lr", "学习率"), ("dropout", "dropout"), ("ls", "label smoothing"), ("bs", "batch size")]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 1.9))
    sens = []
    for ax, (f, lab) in zip(axes, factors):
        for key in ("R0", "R1", "R2", "T0"):
            d = df[(df["model"] == key) & (df["factor"] == f)].copy()
            if d.empty:
                continue
            d["v"] = d["value"].astype(float)
            base = summary(SPEC[key]["baseline"], 42)["best_val_bleu4"]
            d = pd.concat([d, pd.DataFrame([{"v": base_val[key][f], "val_bleu4": base}])]).sort_values("v")
            ax.plot(d["v"], d["val_bleu4"], "o-", ms=3, color=COLORS[key], label=key)
            sens.append({"模型": key, "因素": lab, "取值范围": f"{d['v'].min():g}–{d['v'].max():g}",
                         "最好": d["val_bleu4"].max(), "最差": d["val_bleu4"].min(),
                         "极差": d["val_bleu4"].max() - d["val_bleu4"].min(),
                         "最优取值": f"{d.loc[d['val_bleu4'].idxmax(), 'v']:g}"})
        ax.set_title(lab, fontsize=8)
        if f in ("lr", "bs"):
            ax.set_xscale("log")
            ticks = [3e-4, 1e-3, 3e-3] if f == "lr" else [64, 128, 256]
            ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()
    axes[0].set_ylabel("验证 BLEU-4（seed 42）"); axes[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "fig7_tuning.png"); plt.close(fig)
    write_md(pd.DataFrame(sens).round(2), "tab_sensitivity")
    # 第二轮：组合配置，2 个种子
    rows = []
    for d in sorted((OUTPUT_DIR / "tune2").glob("*_42")):
        name = d.name[:-3]
        ss = [load_json(OUTPUT_DIR / "tune2" / f"{name}_{s}" / "train_summary.json") for s in (42, 43)
              if (OUTPUT_DIR / "tune2" / f"{name}_{s}" / "train_summary.json").exists()]
        cfg = load_json(d / "config.json")["config"]
        sets = {"lr": cfg["train"]["lr"], "dropout": cfg["model"]["dropout"], "ls": cfg["train"]["label_smoothing"],
                "bs": cfg["train"]["batch_size"], "layers": cfg["model"].get("num_layers", cfg["model"].get("num_encoder_layers"))}
        rows.append({"组合": name, **sets, "验证 BLEU-4 (2 种子)": ms([s["best_val_bleu4"] for s in ss]),
                     "最佳 epoch": ms([s["best_epoch"] for s in ss], "{:.0f}")})
    write_md(pd.DataFrame(rows), "tab_tuning_round2")


# ---------------------------------------------------------------- 第 7 章 解码
def fig8_beam():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.1))
    rows = []
    for key in ("R2", "T0"):
        name = SPEC[key]["final"]
        for alpha, ls in ((0.0, "--"), (1.0, "-")):
            pts = []
            for k in (1, 3, 5, 10):
                e = load_eval(name, 42, f"valid_b{k}_a{alpha if k > 1 else 0.0}_best")
                if e:
                    pts.append((k, e["bleu4"], e["len_ratio"], e["sent_per_sec"]))
            if not pts:
                continue
            k, b, lr, sp = zip(*pts)
            lab = f"{key} α={alpha}"
            axes[0].plot(k, b, ls, marker="o", ms=3, color=COLORS[key], label=lab)
            axes[1].plot(k, lr, ls, marker="o", ms=3, color=COLORS[key], label=lab)
            axes[2].plot(k, sp, ls, marker="o", ms=3, color=COLORS[key], label=lab)
    for d in sorted((OUTPUT_DIR).glob("F_*_42/eval/valid_b*_best.json")) + sorted(OUTPUT_DIR.glob("F_*_42/eval/valid_b*_avg.json")):
        e = load_json(d)
        rows.append({"run": d.parts[-3], "beam": e["beam"], "alpha": e["alpha"], "ckpt": e["ckpt"],
                     "bleu4": e["bleu4"], "len_ratio": e["len_ratio"], "sent/s": e["sent_per_sec"]})
    for ax, t in zip(axes, ("(a) 验证 BLEU-4", "(b) 长度比 hyp/ref", "(c) 解码速度 句/秒")):
        ax.set_xscale("log", base=2); ax.set_xticks([1, 3, 5, 10]); ax.set_xticklabels(["1", "3", "5", "10"])
        ax.set_xlabel("beam 大小"); ax.set_title(t, fontsize=8)
    axes[1].axhline(1.0, color="k", lw=0.6, ls=":")
    axes[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "fig8_beam.png"); plt.close(fig)
    if rows:
        write_md(pd.DataFrame(rows).round(3), "tab_decode_grid")


def tab_main():
    rows = []
    for key in SPEC:
        name = SPEC[key]["final"]
        ss = [summary(name, s) for s in seeds_of(name)]
        for tag, dec in (("test_greedy", "贪心"), ("test_final", "最终解码")):
            es = [load_eval(name, s, tag) for s in seeds_of(name)]
            es = [e for e in es if e]
            if not es:
                continue
            rows.append({"模型": LABEL[key], "解码": dec + (f" (beam={es[0]['beam']}, α={es[0]['alpha']}, {es[0]['ckpt'][:-3]})" if tag == "test_final" else ""),
                         "总参数(M)": f"{ss[0]['params']['total']/1e6:.2f}",
                         "非嵌入(M)": f"{ss[0]['params']['non_embedding']/1e6:.2f}",
                         "训练时间(s)": ms([s["train_time_to_best"] for s in ss], "{:.0f}"),
                         "BLEU-1": ms([e["bleu1"] for e in es]), "BLEU-2": ms([e["bleu2"] for e in es]),
                         "BLEU-4": ms([e["bleu4"] for e in es]), "ROUGE-L": ms([e["rougeL"] for e in es]),
                         "BERTScore F1": ms([e["bertscore_f1"] for e in es], "{:.4f}"),
                         "sacreBLEU": ms([e["sacrebleu"] for e in es]), "长度比": ms([e["len_ratio"] for e in es], "{:.3f}")})
    write_md(pd.DataFrame(rows), "tab_main_test")


# ---------------------------------------------------------------- 第 8 章 错误分析
def repeat_rate(tokens, n=2):
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return (len(grams) - len(set(grams))) / max(len(grams), 1)


def sent_bleu(h, r):
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    return 100 * sentence_bleu([tokenize(r)], tokenize(h), smoothing_function=SmoothingFunction().method1)


def rare_recall(preds, train_freq, max_freq=5):
    """参考译文中训练集频次 ≤ max_freq 的词，有多少比例出现在系统译文里。"""
    hit = tot = 0
    for p in preds:
        hyp = set(w.lower() for w in tokenize(p["hyp"]))
        for w in tokenize(p["ref"]):
            if train_freq.get(w.lower(), 0) <= max_freq and w.isalpha():
                tot += 1
                hit += w.lower() in hyp
    return 100 * hit / max(tot, 1), tot


def tab_errors():
    from seq2seq.data import load_split
    from seq2seq.utils import DATA_DIR
    train_freq = Counter(w.lower() for r in load_split(DATA_DIR, "train") for w in tokenize(r["en"]))
    rows, preds = [], {}
    for key in SPEC:
        name = SPEC[key]["final"]
        per_seed = []
        for s in seeds_of(name):
            pr = load_pred(name, s, "test_final")
            if not pr:
                continue
            if s == 42:
                preds[key] = pr
            rep = np.mean([repeat_rate(tokenize(p["hyp"])) > 0 for p in pr]) * 100
            ratio = np.array([len(tokenize(p["hyp"])) / len(tokenize(p["ref"])) for p in pr])
            ref_vocab = Counter(w.lower() for p in pr for w in tokenize(p["ref"]))
            hyp_vocab = Counter(w.lower() for p in pr for w in tokenize(p["hyp"]))
            rr, n_rare = rare_recall(pr, train_freq)
            per_seed.append([rep, (ratio < 0.7).mean() * 100, (ratio > 1.3).mean() * 100, len(hyp_vocab), len(ref_vocab),
                             np.mean([p["hyp"] == p["ref"] for p in pr]) * 100, rr, n_rare])
        if not per_seed:
            continue
        v = np.array(per_seed)
        rows.append({"模型": LABEL[key], "含重复 2-gram 的句子(%)": ms(v[:, 0]), "过短 (hyp/ref<0.7)(%)": ms(v[:, 1]),
                     "过长 (>1.3)(%)": ms(v[:, 2]), "译文词汇量": ms(v[:, 3], "{:.0f}"),
                     "参考词汇量": f"{v[0, 4]:.0f}", "与参考完全一致(%)": ms(v[:, 5]),
                     f"低频词(训练频次≤5, n={int(v[0, 7])})召回(%)": ms(v[:, 6])})
    write_md(pd.DataFrame(rows), "tab_errors")
    if not preds:
        return
    # 样例：R0 / R1 / T0 在同一句上的输出，按句级 BLEU 选不同类型
    keys = [k for k in ("R0", "R1", "R2", "T0") if k in preds]
    sb = {k: np.array([sent_bleu(p["hyp"], p["ref"]) for p in preds[k]]) for k in keys}
    n = len(preds[keys[0]])
    srcl = np.array([len(p["src"].split()) for p in preds[keys[0]]])
    cats = {
        "都对": np.where((sb["R0"] > 60) & (sb["R2"] > 60) & (sb["T0"] > 60))[0],
        "R0 错、注意力模型对（长句）": np.where((sb["R0"] < 20) & (sb["R2"] > 50) & (sb["T0"] > 50) & (srcl >= 14))[0],
        "R2 错、T0 对": np.where((sb["R2"] < 25) & (sb["T0"] > 55))[0],
        "T0 错、R2 对": np.where((sb["T0"] < 25) & (sb["R2"] > 55))[0],
        "都低分": np.where((sb["R0"] < 15) & (sb["R2"] < 15) & (sb["T0"] < 15))[0],
    }
    ex = []
    for cat, idx in cats.items():
        for i in list(idx[:3]):
            ex.append({"类型": cat, "id": int(i), "源句": preds[keys[0]][i]["src"], "参考": preds[keys[0]][i]["ref"],
                       **{k: preds[k][i]["hyp"] for k in keys}, **{f"{k} sBLEU": round(float(sb[k][i]), 1) for k in keys}})
    save_json({"counts": {c: int(len(i)) for c, i in cats.items()}, "examples": ex, "n": n}, TAB / "examples.json")
    # BLEU 低但 BERTScore 高的同义改写
    k = "T0"
    pr = preds[k]
    cand = sorted([(p["bertscore_f1"] - sb[k][i] / 100, i) for i, p in enumerate(pr) if "bertscore_f1" in p and sb[k][i] < 20], reverse=True)
    save_json([{"id": i, "ref": pr[i]["ref"], "hyp": pr[i]["hyp"], "sentBLEU": round(float(sb[k][i]), 1),
                "BERTScore": round(pr[i]["bertscore_f1"], 4)} for _, i in cand[:8]], TAB / "bleu_vs_bertscore.json")
    # 指标相关性（句级）
    bs = np.array([p["bertscore_f1"] for p in pr])
    save_json({"pearson_sentbleu_bertscore": float(np.corrcoef(sb[k], bs)[0, 1])}, TAB / "metric_corr.json")


# ---------------------------------------------------------------- 第 8 章 注意力对比 + 生成过程
def fig9_attention():
    r1 = torch.load(run_dir(SPEC["R1"]["final"], 42) / "eval" / "probe_test.pt", weights_only=False)
    t1 = torch.load(run_dir(SPEC["T1"]["final"], 42) / "eval" / "probe_test.pt", weights_only=False)
    meta = load_json(TAB / "fig3_meta.json") if (TAB / "fig3_meta.json").exists() else {"example_idx": 0}
    i = meta.get("fig9_idx", meta["example_idx"])
    if "layer_head_attn" not in t1["records"][i]:
        i = next(j for j, r in enumerate(t1["records"]) if "layer_head_attn" in r and 9 <= len(r["src_pieces"]) <= 14)
    fig = plt.figure(figsize=(7.4, 3.6))
    gs = fig.add_gridspec(2, 6)
    rec = r1["records"][i]
    heat(fig.add_subplot(gs[:, 0:2]), rec["attn"].numpy(), rec["src_pieces"], rec["hyp_pieces"], "(a) R1 Bahdanau")
    rt = t1["records"][i]
    lh = rt["layer_head_attn"].numpy()  # (L,h,T,S)
    heat(fig.add_subplot(gs[:, 2:4]), lh[-1].mean(0), rt["src_pieces"], rt["hyp_pieces"], "(b) T1 末层交叉注意力（头平均）")
    for j, (l, h) in enumerate([(0, 0), (lh.shape[0] - 1, 0), (lh.shape[0] - 1, 3), (lh.shape[0] - 1, 6)]):
        ax = fig.add_subplot(gs[j // 2, 4 + j % 2])
        ax.imshow(lh[l, h], aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"L{l + 1} H{h + 1}", fontsize=7)
    fig.suptitle(f"测试集第 {i} 句：{' '.join(p.replace('▁', '') for p in rec['src_pieces'][:-1])}", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig9_attention_compare.png"); plt.close(fig)
    # 注意力熵与逐层集中度
    ent = {}
    for key in ("R1", "R2", "T1"):
        p = run_dir(SPEC[key]["final"], 42) / "eval" / "probe_test.pt"
        if p.exists():
            ent[key] = torch.load(p, weights_only=False)["mean_entropy"]
    layer_ent = []
    for r in t1["records"][:50]:
        a = r["layer_head_attn"].clamp_min(1e-12)
        layer_ent.append((-(a * a.log()).sum(-1)).mean(dim=(1, 2)).numpy())  # (L,)
    ent["T1_by_layer"] = np.mean(layer_ent, 0).tolist()
    save_json(ent, TAB / "attention_entropy.json")


def fig11_generation():
    """生成过程：同一句话逐步 top-5 候选概率（R0 vs T0），展示不确定性在何处出现。"""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.4))
    meta = load_json(TAB / "fig3_meta.json")
    i = meta["example_idx"]
    from seq2seq.tokenizer import Tokenizer
    tok = Tokenizer(ARTIFACT_DIR / "spm8000" / "spm.model")
    for ax, key in zip(axes, ("R0", "T1")):
        p = run_dir(SPEC[key]["final"], 42) / "eval" / "probe_test.pt"
        rec = torch.load(p, weights_only=False)["records"][i]
        tp, ti = rec["top_p"].numpy(), rec["top_i"].numpy()
        T = len(rec["hyp_pieces"])
        ax.imshow(tp[:T].T, aspect="auto", cmap="Oranges", vmin=0, vmax=1)
        for t in range(T):
            for r in range(5):
                ax.text(t, r, tok.id_to_piece(int(ti[t, r])).replace("▁", ""), ha="center", va="center", fontsize=5,
                        rotation=90 if r else 0, color="k")
        ax.set_yticks(range(5)); ax.set_yticklabels([f"top{r + 1}" for r in range(5)], fontsize=6)
        ax.set_xticks(range(T)); ax.set_xticklabels([str(t + 1) for t in range(T)], fontsize=6)
        ax.set_xlabel("解码步"); ax.set_title(f"{LABEL[key]}：每步 top-5 候选（颜色=概率）", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig11_generation.png"); plt.close(fig)


# ---------------------------------------------------------------- 第 9 章 拓展
def fig10_ablation():
    root = OUTPUT_DIR / "abl"
    rows = []
    for name, lab in (("pe_sin", "正弦 PE"), ("pe_learned", "可学习 PE"), ("pe_rope", "RoPE")):
        dirs = [OUTPUT_DIR / f"{SPEC['T1']['final']}_{s}" if name == "pe_sin" else root / f"{name}_{s}" for s in SEEDS]
        ss = [load_json(d / "train_summary.json") for d in dirs if (d / "train_summary.json").exists()]
        if ss:
            rows.append({"变体": lab, "参数(M)": ss[0]["params"]["total"] / 1e6, "最佳验证 BLEU-4": ms([s["best_val_bleu4"] for s in ss]),
                         "最佳 epoch": ms([s["best_epoch"] for s in ss], "{:.1f}"), "_m": np.mean([s["best_val_bleu4"] for s in ss]),
                         "_s": np.std([s["best_val_bleu4"] for s in ss])})
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.1))
    if rows:
        df = pd.DataFrame(rows)
        axes[0].bar(df["变体"], df["_m"], yerr=df["_s"], capsize=3, color=["#d62728", "#ff7f0e", "#9467bd"][: len(df)])
        axes[0].set_ylim(df["_m"].min() - 2, df["_m"].max() + 1.5); axes[0].set_title("(a) 位置编码（T1，3 种子）", fontsize=8)
        axes[0].set_ylabel("验证 BLEU-4")
        write_md(df.drop(columns=["_m", "_s"]), "tab_pe")
    rows = []
    for key, prefix in (("R2", "size_R2"), ("T0", "size_T0")):
        pts = []
        for d in sorted(root.glob(f"{prefix}_*_42")):
            s = load_json(d / "train_summary.json") if (d / "train_summary.json").exists() else None
            if s:
                pts.append((s["params"]["total"] / 1e6, s["best_val_bleu4"], d.name))
        main = summary(SPEC[key]["final"], 42)
        if main:
            pts.append((main["params"]["total"] / 1e6, main["best_val_bleu4"], SPEC[key]["final"]))
        pts.sort()
        if pts:
            x, y, n = zip(*pts)
            axes[1].plot(x, y, "o-", color=COLORS[key], label=LABEL[key])
            rows += [{"模型": key, "参数(M)": a, "验证 BLEU-4": b, "run": c} for a, b, c in pts]
    axes[1].set_xscale("log"); axes[1].set_xticks([2.4, 7.6, 15.5]); axes[1].set_xticklabels(["2.4", "7.6", "15.5"])
    axes[1].minorticks_off(); axes[1].set_xlabel("总参数 (M)"); axes[1].set_title("(b) 参数规模曲线（seed 42）", fontsize=8)
    axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig10_ablation.png"); plt.close(fig)
    if rows:
        write_md(pd.DataFrame(rows).round(3), "tab_size")


ALL = {"fig1": fig1_data, "params": tab_params, "fig2": fig2_rnn, "fig3": lambda: fig3_length("test_final"),
       "fig4": fig4_grad, "fig5": fig5_transformer, "fig6": fig6_compare, "fig7": fig7_tuning, "fig8": fig8_beam,
       "main": tab_main, "errors": tab_errors, "fig9": fig9_attention, "fig11": fig11_generation, "fig10": fig10_ablation}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    SPEC.update(load_json(OUTPUT_DIR / "final_spec.json"))
    for k in args.only or ALL:
        try:
            ALL[k]()
            print("ok", k)
        except Exception as e:  # 单个图失败不影响其他图
            import traceback
            traceback.print_exc()
            print("FAILED", k, e)


if __name__ == "__main__":
    main()
