#!/bin/sh
# Build the manuscript, the blinded manuscript and the title page (all on the journal
# template preamble in manuscript/preamble.tex) in a scratch folder:
#   sh build.sh [outdir]
set -e
SRC=$(cd "$(dirname "$0")" && pwd)
B=${1:-/tmp/build_p4}
rm -rf "$B"; mkdir -p "$B"
cp "$SRC"/manuscript/*.tex "$SRC"/figures/*.png "$B"/
cd "$B"
[ -f abstract.tex ] || printf '%s\n' 'Abstract.' > abstract.tex
[ -f simnumbers.tex ] || : > simnumbers.tex
grep -q 'spjText' simnumbers.tex numbers.tex || printf '%s\n' '\providecommand{\spjText}{}' >> simnumbers.tex
# blinded manuscript: no author block, acknowledgements on the title page, repository link withheld
sed -e 's/^\\input{authors.tex}/%% author block removed for double-blind review/' -e 's/^\\input{backmatter.tex}/\\input{backmatter_blind.tex}/' manuscript.tex > manuscript_blinded.tex
sed -e '/^\\section\*{Acknowledgements}/,/^$/d' \
    -e 's#available at \\url{https://github.com/ApamehD/nigeria-conflict-tsnbnar}#available from a public repository whose address is given on the title page#' \
    backmatter.tex > backmatter_blind.tex
for f in manuscript manuscript_blinded title_page; do
  for i in 1 2 3; do pdflatex -interaction=nonstopmode $f.tex > /dev/null 2>&1 || true; done
  printf '%s: ' $f; pdfinfo $f.pdf 2>/dev/null | grep Pages || echo "no pdf"
  grep -E "^!|Overfull|Citation.*undefined|Reference.*undefined|undefined control" $f.log | sort | uniq -c || true
done
