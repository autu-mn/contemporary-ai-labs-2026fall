from pathlib import Path
from typing import List

import sentencepiece as spm

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


def train_sentencepiece(texts: List[str], model_prefix: Path, vocab_size: int, model_type: str = "bpe") -> None:
    """只用训练集文本训练德英共享子词模型。"""
    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    corpus = model_prefix.with_suffix(".corpus.txt")
    corpus.write_text("\n".join(texts) + "\n", encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=1.0,
        pad_id=PAD_ID,
        unk_id=UNK_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        normalization_rule_name="identity",  # NFC 已在预处理中完成，这里不再改写文本
        num_threads=16,
        minloglevel=2,
    )
    corpus.unlink()


class Tokenizer:
    def __init__(self, model_file: Path):
        self.sp = spm.SentencePieceProcessor(model_file=str(model_file))

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text: str) -> List[int]:
        return self.sp.encode(text, out_type=int)

    def pieces(self, text: str) -> List[str]:
        return self.sp.encode(text, out_type=str)

    def decode(self, ids: List[int]) -> str:
        ids = [i for i in ids if i not in (PAD_ID, BOS_ID, EOS_ID)]
        return self.sp.decode(ids)

    def id_to_piece(self, i: int) -> str:
        return self.sp.id_to_piece(i)
