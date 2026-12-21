#!/bin/sh
# Rebuild the instructor PDFs from source. Needs tectonic (https://tectonic-typesetting.github.io).
# Optional first step, to regenerate the numbers from results/:  (cd ../.. && python scripts/p1d_numbers.py > instructor_handoff/RETECO/paper/numbers.tex)
set -e
cd "$(dirname "$0")"
tectonic figures/architecture.tex
(cd paper && tectonic reteco_system_paper.tex)
(cd slides && tectonic reteco_slides.tex)
mv paper/reteco_system_paper.pdf RETECO_SemEval2027_Task1_Paper_InstructorReview.pdf
mv slides/reteco_slides.pdf RETECO_Instructor_Presentation.pdf
for f in RETECO_SemEval2027_Task1_Paper_InstructorReview.pdf RETECO_Instructor_Presentation.pdf; do
  printf '%s: ' "$f"; pdfinfo "$f" 2>/dev/null | awk '/^Pages/{print $2 " pages"}' || echo built
done
