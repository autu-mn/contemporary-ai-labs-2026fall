#!/usr/bin/env bash
# 编译 report.tex -> report.pdf（在仓库根目录执行：bash code/scripts/build_tex.sh）
# 需要 xelatex（TeX Live，含 ctex 与 fandol）或 tectonic（conda install -c conda-forge tectonic）。
# 系统里同名的 Type1 版 TeX Gyre Termes 会让 tectonic 误选粗体，这里用一份只含 OTF 字体的局部 fontconfig 规避。
set -euo pipefail
cd "$(dirname "$0")/../.."
if command -v xelatex >/dev/null 2>&1 && kpsewhich ctexart.cls >/dev/null 2>&1; then
  xelatex -interaction=nonstopmode report.tex >/dev/null && xelatex -interaction=nonstopmode report.tex >/dev/null
else
  TECTONIC=${TECTONIC:-tectonic}
  FONTDIR="$PWD/report_tex/fonts"
  mkdir -p "$FONTDIR"
  cp -n "$(kpsewhich texgyretermes-regular.otf | xargs dirname)"/texgyretermes-*.otf "$FONTDIR"/ 2>/dev/null || true
  cat > report_tex/fonts.conf <<EOF
<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<fontconfig><dir>$FONTDIR</dir><cachedir>$PWD/report_tex/fontcache</cachedir></fontconfig>
EOF
  FONTCONFIG_FILE="$PWD/report_tex/fonts.conf" "$TECTONIC" report.tex
fi
pdfinfo report.pdf 2>/dev/null | grep Pages || true
