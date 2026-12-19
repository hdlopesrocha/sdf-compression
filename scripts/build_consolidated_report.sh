#!/usr/bin/env bash
# Rebuild the single consolidated technical report:
#   1. compile the specialist report PDFs from their LaTeX sources,
#   2. regenerate the complete algorithm/LOD picture gallery,
#   3. compile docs/report/technical_report.pdf merging all reports,
#   4. remove temporary standalone specialist PDFs, leaving only the single report PDF.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STANDALONE_PDFS=(
  docs/neural_evolutionary_sdf.pdf
  docs/neural_evolution_advanced_optimization.pdf
  docs/evolved_hierarchical_sdf_compression.pdf
  docs/ehsc_benchmark.pdf
  docs/report/recursive_design_report.pdf
  docs/report/self_optimizing_sdf.pdf
  docs/report/sdf_symbol_dictionary_design.pdf
  docs/report/multi_codec_sdf_compression_design.pdf
  docs/report/photosphere_material_lab_design.pdf
)
cleanup() {
  for f in "${STANDALONE_PDFS[@]}"; do
    rm -f "$ROOT/$f"
  done
}
trap cleanup EXIT

build_pdf() {
  local dir="$1" name="$2"
  (
    cd "$ROOT/$dir"
    pdflatex -interaction=nonstopmode -halt-on-error "$name.tex" >/dev/null
    if grep -q '\\bibliography{' "$name.tex"; then
      BIBINPUTS="$ROOT/docs/report:" bibtex "$name" >/dev/null 2>&1 || true
    fi
    pdflatex -interaction=nonstopmode -halt-on-error "$name.tex" >/dev/null
    pdflatex -interaction=nonstopmode -halt-on-error "$name.tex" >/dev/null
  )
}

build_pdf docs neural_evolutionary_sdf
build_pdf docs neural_evolution_advanced_optimization
build_pdf docs evolved_hierarchical_sdf_compression
build_pdf docs ehsc_benchmark
build_pdf docs/report recursive_design_report
build_pdf docs/report self_optimizing_sdf
build_pdf docs/report sdf_symbol_dictionary_design
build_pdf docs/report multi_codec_sdf_compression_design
build_pdf docs/report photosphere_material_lab_design

python3 scripts/generate_report_gallery.py

(
  cd "$ROOT/docs/report"
  pdflatex -interaction=nonstopmode -halt-on-error technical_report.tex >/dev/null
  if grep -q '\\bibliography{' technical_report.tex; then
    bibtex technical_report >/dev/null 2>&1 || true
  fi
  pdflatex -interaction=nonstopmode -halt-on-error technical_report.tex >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error technical_report.tex >/dev/null
)

# Compress the merged PDF for web/GitHub preview (keeps all pages, bookmarks, text and image clarity).
gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite -dCompatibilityLevel=1.5 \
  -dPDFSETTINGS=/ebook -dDetectDuplicateImages=true -dColorImageResolution=150 \
  -dGrayImageResolution=150 -dMonoImageResolution=300 -dJPEGQ=85 -dUseFastColor=true \
  -dAutoRotatePages=/None -sOutputFile="$ROOT/docs/report/technical_report.compact.pdf" \
  "$ROOT/docs/report/technical_report.pdf"
mv "$ROOT/docs/report/technical_report.compact.pdf" "$ROOT/docs/report/technical_report.pdf"
mkdir -p "$ROOT/web/public/report"
cp "$ROOT/docs/report/technical_report.pdf" "$ROOT/web/public/report/technical_report.pdf"

echo "Built $ROOT/docs/report/technical_report.pdf (single consolidated report, compact web copy synced)"
