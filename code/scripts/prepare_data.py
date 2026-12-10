"""预处理：NFC 规范化 -> 仅用 train 训练德英共享 SentencePiece BPE -> 各划分 id 化并统计。

python code/scripts/prepare_data.py --vocab-size 8000
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seq2seq.data import load_split  # noqa: E402
from seq2seq.tokenizer import Tokenizer, train_sentencepiece  # noqa: E402
from seq2seq.utils import ARTIFACT_DIR, DATA_DIR, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    out = args.out_dir or ARTIFACT_DIR / f"spm{args.vocab_size}"
    out.mkdir(parents=True, exist_ok=True)

    splits = {s: load_split(args.data_dir, s) for s in ("train", "valid", "test")}
    train_texts = [r["de"] for r in splits["train"]] + [r["en"] for r in splits["train"]]
    train_sentencepiece(train_texts, out / "spm", args.vocab_size)
    tok = Tokenizer(out / "spm.model")

    train_words = {lang: Counter(w for r in splits["train"] for w in r[lang].split()) for lang in ("de", "en")}
    stats = {"vocab_size": tok.vocab_size}
    for split, rows in splits.items():
        enc = {lang: [tok.encode(r[lang]) for r in rows] for lang in ("de", "en")}
        torch.save(enc, out / f"{split}.ids.pt")
        s = {"n": len(rows)}
        for lang in ("de", "en"):
            words = [r[lang].split() for r in rows]
            n_words = sum(len(w) for w in words)
            n_sub = sum(len(e) for e in enc[lang])
            oov = sum(1 for ws in words for w in ws if w not in train_words[lang])
            unk = sum(1 for e in enc[lang] for i in e if i == 1)
            wl = np.array([len(w) for w in words])
            sl = np.array([len(e) for e in enc[lang]])
            s[lang] = {
                "words_mean": float(wl.mean()), "words_max": int(wl.max()),
                "subwords_mean": float(sl.mean()), "subwords_max": int(sl.max()),
                "subwords_per_word": n_sub / n_words,
                "word_oov_rate": oov / n_words,
                "unk_rate": unk / n_sub,
                "word_len_hist": np.bincount(wl).tolist(),
            }
        stats[split] = s
    examples = []
    for r in splits["valid"][:5]:
        examples.append({"de": r["de"], "de_pieces": tok.pieces(r["de"]), "en_pieces": tok.pieces(r["en"])})
    stats["examples"] = examples
    save_json(stats, out / "data_stats.json")
    print(f"saved to {out}; vocab={tok.vocab_size}")
    for split in ("train", "valid", "test"):
        d = stats[split]
        print(split, d["n"], "de sub/word %.3f oov %.4f" % (d["de"]["subwords_per_word"], d["de"]["word_oov_rate"]),
              "en sub/word %.3f oov %.4f" % (d["en"]["subwords_per_word"], d["en"]["word_oov_rate"]))


if __name__ == "__main__":
    main()
