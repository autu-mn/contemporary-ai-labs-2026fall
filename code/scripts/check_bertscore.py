"""复现作业中的 BERTScore 示例（期望 Average F1 ≈ 0.8792），确认离线加载与默认参数无误。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seq2seq.utils import OUTPUT_DIR, save_json, setup_bertscore_cache  # noqa: E402

setup_bertscore_cache()
from bert_score import score  # noqa: E402

cands = ["The cat sits on the mat.", "A man is playing guitar."]
refs = ["A cat is sitting on the mat.", "Someone plays a guitar."]
P, R, F1 = score(cands, refs, model_type="microsoft/deberta-large-mnli", lang="en", verbose=True)
print("Precision:", P.tolist())
print("Recall:", R.tolist())
print("F1:", F1.tolist())
print("Average F1:", F1.mean().item())
save_json({"P": P.tolist(), "R": R.tolist(), "F1": F1.tolist(), "avg_f1": F1.mean().item(), "expected": 0.879202663898468},
          OUTPUT_DIR / "bertscore_check.json")
