#!/bin/sh
# Assemble the public repository for paper 4 (code, derived output, figures, manuscript source).
# The ACLED counts and any file that holds them (data/raw/acled_*.csv, output/app_arrays.npz) are left out.
#   sh code/07_repo.sh OUTDIR
set -e
SRC=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-/tmp/p4_repo}
rm -rf "$OUT"; mkdir -p "$OUT/code" "$OUT/data/raw" "$OUT/output" "$OUT/figures" "$OUT/manuscript"
cp "$SRC"/code/*.py "$SRC"/code/07_repo.sh "$OUT/code/"
cp "$SRC"/data/raw/nga_adm1_adjacency_codab.txt "$SRC"/data/raw/nga_adm1_simplified.txt "$SRC"/data/raw/SOURCE.md "$OUT/data/raw/"
for f in app_results.json app_spj.json app_hinge.json sim_raw.jsonl sim_spj.jsonl; do
  [ -f "$SRC/output/$f" ] && cp "$SRC/output/$f" "$OUT/output/"
done
cp "$SRC"/figures/*.png "$OUT/figures/"
cp "$SRC"/manuscript/*.tex "$OUT/manuscript/"
cp "$SRC"/build.sh "$SRC"/README.md "$OUT/"
cat > "$OUT/.gitignore" <<'EOF'
__pycache__/
*.aux
*.log
*.out
data/raw/acled_*.csv
output/app_arrays.npz
EOF
cat > "$OUT/LICENSE" <<'EOF'
MIT License

Copyright (c) 2026 Godswill Apameh Dongnaan, Kingsley Chinedu Nwankwo and Rauf Ibrahim

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
EOF
# no file in the repository may carry the event counts
if grep -rl "acled_events_state_month" "$OUT/output" 2>/dev/null; then echo "check output files"; fi
find "$OUT" -type f | wc -l
