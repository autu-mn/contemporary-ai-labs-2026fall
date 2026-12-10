"""统一评测：BLEU-1/2/4（语料级累积 BLEU）、ROUGE-L、BERTScore。所有模型共用这一份代码。"""
from typing import Dict, List

from nltk.translate.bleu_score import corpus_bleu
from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a

from .utils import setup_bertscore_cache

_tok13a = Tokenizer13a()
BLEU_WEIGHTS = {"bleu1": (1, 0, 0, 0), "bleu2": (0.5, 0.5, 0, 0), "bleu4": (0.25, 0.25, 0.25, 0.25)}


def tokenize(s: str) -> List[str]:
    return _tok13a(s).split()


def bleu_scores(hyps: List[str], refs: List[str]) -> Dict[str, float]:
    h = [tokenize(x) for x in hyps]
    r = [[tokenize(x)] for x in refs]
    return {k: 100 * corpus_bleu(r, h, weights=w) for k, w in BLEU_WEIGHTS.items()}


def sacrebleu_score(hyps: List[str], refs: List[str]) -> float:
    import sacrebleu
    return sacrebleu.corpus_bleu(hyps, [refs]).score


def rouge_l(hyps: List[str], refs: List[str]) -> float:
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"])
    return 100 * sum(sc.score(r, h)["rougeL"].fmeasure for h, r in zip(hyps, refs)) / len(hyps)


def bert_score_f1(hyps: List[str], refs: List[str], return_all: bool = False):
    """按作业要求：model_type="microsoft/deberta-large-mnli"，其余参数默认，返回 Average F1。"""
    setup_bertscore_cache()
    from bert_score import score
    _, _, F1 = score(hyps, refs, model_type="microsoft/deberta-large-mnli", lang="en", verbose=False)
    return (F1.mean().item(), F1.tolist()) if return_all else F1.mean().item()


def evaluate_all(hyps: List[str], refs: List[str], with_bertscore: bool = True) -> Dict[str, float]:
    m = bleu_scores(hyps, refs)
    m["sacrebleu"] = sacrebleu_score(hyps, refs)
    m["rougeL"] = rouge_l(hyps, refs)
    hl = sum(len(tokenize(x)) for x in hyps)
    rl = sum(len(tokenize(x)) for x in refs)
    m["len_ratio"] = hl / rl
    if with_bertscore:
        m["bertscore_f1"] = bert_score_f1(hyps, refs)
    return m
