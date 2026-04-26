#!/usr/bin/env bash
# Rebuild all output formats from the LaTeX source.
#
# Usage:  ./build.sh           # builds PDF + DOCX + Markdown from main.tex
#         ./build.sh pdf       # PDF only
#         ./build.sh docx      # DOCX only
#         ./build.sh md        # Markdown only
#
# The DOCX is the easiest format to edit if you don't know LaTeX.
# After editing main.docx in Word/Pages, run `./build.sh from-docx`
# to push the changes back into a clean PDF.

set -euo pipefail
cd "$(dirname "$0")"

target="${1:-all}"

build_pdf() {
  echo "==> Building PDF via tectonic"
  tectonic main.tex
  echo "    main.pdf written"
}

build_docx() {
  echo "==> Building DOCX via pandoc (from LaTeX)"
  pandoc main.tex --bibliography=references.bib --citeproc -s -o main.docx
  echo "    main.docx written"
}

build_md() {
  echo "==> Building Markdown via pandoc"
  pandoc main.tex --bibliography=references.bib --citeproc --wrap=preserve -s -o main.md
  echo "    main.md written"
}

from_docx() {
  echo "==> Rebuilding LaTeX + PDF from edited main.docx"
  pandoc main.docx -o main_from_docx.tex
  echo "    Wrote main_from_docx.tex (review and merge into main.tex)"
}

case "$target" in
  all)       build_pdf; build_docx; build_md ;;
  pdf)       build_pdf ;;
  docx)      build_docx ;;
  md)        build_md ;;
  from-docx) from_docx ;;
  *) echo "Unknown target: $target"; exit 1 ;;
esac
