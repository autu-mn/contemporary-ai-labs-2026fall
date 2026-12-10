"""打包提交文件：code/、report.pdf、README.md、requirements.txt（不含数据集、模型和权重）。

python code/scripts/make_zip.py --name 学号_姓名 [--report report.pdf]
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXCLUDE_SUFFIX = {".pt", ".pth", ".bin", ".safetensors", ".jsonl", ".pyc", ".npy"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="学号_姓名")
    ap.add_argument("--report", type=Path, default=ROOT / "report.pdf")
    args = ap.parse_args()
    report = args.report if args.report.exists() else ROOT / "report_draft.pdf"
    out = ROOT / "dist" / f"{args.name}_Seq2Seq.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((ROOT / "code").rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix not in EXCLUDE_SUFFIX:
                z.write(f, f.relative_to(ROOT))
        z.write(report, "report.pdf")
        z.write(ROOT / "README.md", "README.md")
        z.write(ROOT / "requirements.txt", "requirements.txt")
    names = zipfile.ZipFile(out).namelist()
    bad = [n for n in names if Path(n).suffix in EXCLUDE_SUFFIX]
    assert not bad, bad
    print(f"{out}  ({out.stat().st_size / 1024:.0f} KB, {len(names)} files, report={report.name})")


if __name__ == "__main__":
    main()
