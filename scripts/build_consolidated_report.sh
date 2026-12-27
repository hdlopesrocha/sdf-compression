#!/usr/bin/env bash
# Rebuild the single unified technical paper:
#   1. regenerate the complete algorithm/LOD picture gallery,
#   2. compile docs/report/technical_report.tex with BibTeX and pdfLaTeX,
#   3. compress the unified PDF for web/GitHub preview and sync the web copy.
# The former specialist reports are integrated as internal sections under
# docs/report/unified/; no standalone specialist PDFs are built or appended.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python3 scripts/generate_report_gallery.py
python3 scripts/generate_prototype_report.py

(
  cd "$ROOT/docs/report"
  pdflatex -interaction=nonstopmode -halt-on-error technical_report.tex >/dev/null
  if grep -q '\\bibliography{' technical_report.tex; then
    BIBINPUTS="$ROOT/docs/report:" bibtex technical_report >/dev/null 2>&1 || true
  fi
  pdflatex -interaction=nonstopmode -halt-on-error technical_report.tex >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error technical_report.tex >/dev/null
  if grep -qE 'There were undefined references|Citation .* undefined|multiply defined' technical_report.log; then
    echo "Unified report has unresolved references or duplicate labels:" >&2
    grep -nE 'There were undefined references|Citation .* undefined|multiply defined' technical_report.log >&2
    exit 1
  fi
)

# Compress the unified PDF for web/GitHub preview (keeps all pages, bookmarks, text and image clarity).
gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite -dCompatibilityLevel=1.5 \
  -dPDFSETTINGS=/ebook -dDetectDuplicateImages=true -dColorImageResolution=150 \
  -dGrayImageResolution=150 -dMonoImageResolution=300 -dJPEGQ=85 -dUseFastColor=true \
  -dAutoRotatePages=/None -sOutputFile="$ROOT/docs/report/technical_report.compact.pdf" \
  "$ROOT/docs/report/technical_report.pdf"
mv "$ROOT/docs/report/technical_report.compact.pdf" "$ROOT/docs/report/technical_report.pdf"
mkdir -p "$ROOT/web/public/report"
cp "$ROOT/docs/report/technical_report.pdf" "$ROOT/web/public/report/technical_report.pdf"

echo "Built $ROOT/docs/report/technical_report.pdf (single unified paper, compact web copy synced)"
