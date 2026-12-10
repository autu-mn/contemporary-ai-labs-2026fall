"""把 report.md 转成 HTML，再用 LibreOffice 导出 report_draft.pdf，用于估算页数（正式版需套用课程模板）。

python code/scripts/build_report.py
"""
import re
import subprocess
from pathlib import Path

import markdown
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
WIDTH = 520  # 像素，约为版心宽度的 80%
CSS = """
@page { size: A4; margin: 1.6cm 1.5cm; }
body { font-family: 'Noto Serif CJK SC', 'Noto Serif CJK JP', serif; font-size: 9.5pt; line-height: 1.35; }
h1 { font-size: 15pt; text-align: center; margin: 0 0 4pt; }
h2 { font-size: 11.5pt; margin: 8pt 0 3pt; }
p, li { margin: 2pt 0; text-align: justify; }
table { border-collapse: collapse; font-size: 7.5pt; margin: 3pt auto; }
th, td { border: 0.5pt solid #444; padding: 1pt 3pt; }
img { display: block; margin: 2pt auto 0; }
em { font-size: 8pt; }
hr { display: none; }
"""

LATEX = [(r"\\overrightarrow\{h\}", "h→"), (r"\\overleftarrow\{h\}", "h←"), (r"\\tanh", "tanh"), (r"\\mathrm\{softmax\}", "softmax"),
         (r"\\mathrm\{LN\}", "LN"), (r"\\mathrm\{Sublayer\}", "Sublayer"), (r"\\sqrt\{([^}]*)\}", r"√\1"), (r"\\top", "ᵀ"),
         (r"\\equiv", "≡"), (r"\\leftarrow", "←"), (r"\\alpha", "α"), (r"\^\{-1/2\}", "^(-1/2)"), (r"_\{([^}]*)\}", r"_\1"),
         (r"\\;", " "), (r"\\,", " ")]


def latex_to_text(s: str) -> str:
    def conv(m):
        t = m.group(1)
        for a, b in LATEX:
            t = re.sub(a, b, t)
        return t.replace("{", "").replace("}", "")
    return re.sub(r"\\\((.+?)\\\)", conv, s)


def separate_lists(md: str) -> str:
    """Python-Markdown 要求列表前有空行（CommonMark 不要求），这里自动补上。"""
    out, prev = [], ""
    for line in md.splitlines():
        is_item = re.match(r"\s*(- |\d+\. )", line) is not None
        if is_item and prev.strip() and not re.match(r"\s*(- |\d+\. )", prev):
            out.append("")
        out.append(line)
        prev = line
    return "\n".join(out)


def main():
    md = separate_lists(latex_to_text((ROOT / "report.md").read_text(encoding="utf-8")))
    html = markdown.markdown(md, extensions=["tables"])
    def img(m):
        path = ROOT / m.group(2)
        w, h = Image.open(path).size
        return f'<img alt="{m.group(1)}" src="{path.as_posix()}" width="{WIDTH}" height="{round(WIDTH * h / w)}" />'

    html = re.sub(r'<img alt="([^"]*)" src="([^"]+)" />', img, html)
    out = ROOT / "report_draft.html"
    out.write_text(f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}</body></html>", encoding="utf-8")
    subprocess.run(["libreoffice", "--headless", "--infilter=HTML (StarWriter)", "--convert-to", "pdf:writer_pdf_Export",
                    "--outdir", str(ROOT), str(out)], check=True, capture_output=True)
    print("written", ROOT / "report_draft.pdf")


if __name__ == "__main__":
    main()
