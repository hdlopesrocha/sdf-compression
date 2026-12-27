#!/usr/bin/env bash
# Compile every standalone report .tex in docs/report/ and docs/ to PDF.
# The unified paper is built separately by build_consolidated_report.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

compile_one() {
  local tex="$1" dir base
  dir="$(dirname "$tex")"
  base="$(basename "$tex" .tex)"
  echo "[report] $tex"
  rm -f "$dir/$base.aux" "$dir/$base.bbl" "$dir/$base.blg" "$dir/$base.out" "$dir/$base.toc"
  (
    cd "$dir"
    pdflatex -interaction=nonstopmode -halt-on-error "$base.tex" >/tmp/report_${base}.log 2>&1
    if grep -q '\\bibliography{' "$base.tex"; then
      BIBINPUTS="$ROOT/docs/report:" bibtex "$base" >/tmp/report_${base}_bib.log 2>&1 || true
      pdflatex -interaction=nonstopmode -halt-on-error "$base.tex" >/tmp/report_${base}.log 2>&1
    fi
    pdflatex -interaction=nonstopmode -halt-on-error "$base.tex" >/tmp/report_${base}.log 2>&1
    if grep -qE 'There were undefined references|Citation .* undefined|multiply defined' "$base.log"; then
      echo "WARN: unresolved references in $tex" >&2
      grep -nE 'There were undefined references|Citation .* undefined|multiply defined' "$base.log" >&2 || true
    fi
  )
  gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite -dCompatibilityLevel=1.5 \
    -dPDFSETTINGS=/ebook -dDetectDuplicateImages=true -dColorImageResolution=150 \
    -dGrayImageResolution=150 -dMonoImageResolution=300 -dJPEGQ=85 -dUseFastColor=true \
    -dAutoRotatePages=/None -sOutputFile="$dir/$base.compact.pdf" "$dir/$base.pdf"
  mv "$dir/$base.compact.pdf" "$dir/$base.pdf"
  rm -f "$dir/$base.aux" "$dir/$base.bbl" "$dir/$base.blg" "$dir/$base.out" "$dir/$base.toc"
}

for tex in docs/report/*.tex; do
  [ "$tex" = "docs/report/technical_report.tex" ] && continue
  grep -q '\\documentclass' "$tex" || continue
  compile_one "$tex"
done
for tex in docs/*.tex; do
  grep -q '\\documentclass' "$tex" || continue
  compile_one "$tex"
done

echo "Built individual report PDFs:"
find docs/report docs -maxdepth 1 -name '*.pdf' -printf '  %p\n' | sort
