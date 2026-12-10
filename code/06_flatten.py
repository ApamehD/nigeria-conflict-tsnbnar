"""Flatten a built manuscript into one .tex file and make a Word copy with pandoc.

Every \\input{...} is replaced by the file's text, so the journal receives one source file per
document, on the journal's own template preamble, plus the figures. The Word copy is for the journal's online system, which prefers
Word files; the PDF built from the LaTeX source is the reference version.
Usage: python 06_flatten.py BUILD_DIR OUT_DIR   (BUILD_DIR as made by build.sh)
"""
import os, re, sys, shutil, subprocess
build, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
PAT = re.compile(r"^\\input\{([^}]+)\}", re.M)


def expand(text, depth=0):
    def rep(m):
        name = m.group(1)
        fn = os.path.join(build, name if name.endswith(".tex") else name + ".tex")
        return expand(open(fn, encoding="utf-8").read().rstrip("\n"), depth + 1)
    assert depth < 10
    return PAT.sub(rep, text)


for stem in ("manuscript_blinded", "title_page"):
    flat = expand(open(os.path.join(build, stem + ".tex"), encoding="utf-8").read())
    assert "\\input{" not in flat
    open(os.path.join(out, stem + ".tex"), "w", encoding="utf-8").write(flat)
for f in sorted(os.listdir(build)):
    if f.startswith("fig") and f.endswith(".png"):
        shutil.copy(os.path.join(build, f), out)

def aux_maps(path):
    """Citation texts and label numbers from a LaTeX .aux file written by natbib and hyperref."""
    cites, labels = {}, {}
    if not os.path.exists(path):
        return cites, labels
    txt = open(path, encoding="utf-8", errors="replace").read()
    for m in re.finditer(r"\\bibcite\{([^}]+)\}\{\{[^}]*\}\{([^}]*)\}\{\{(.*?)\}\}\{\{.*?\}\}\}", txt):
        author = m.group(3).replace(r"{\ss }", "\u00df").replace("~", " ")
        cites[m.group(1)] = (author, m.group(2))
    for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", txt):
        labels[m.group(1)] = m.group(2)
    return cites, labels


def resolve(src, cites, labels):
    """Write citations and cross-references out as text. pandoc drops natbib citations that point
    to a thebibliography list and leaves \\ref and \\eqref as [key], so the Word copy would lose them."""
    def cite(m):
        kind, opt1, opt2, keys = m.group(1), m.group(2), m.group(3), m.group(4).split(",")
        pre, post = (opt1, opt2) if opt2 is not None else ("", opt1 or "")
        items = [cites[k.strip()] for k in keys]
        if kind == "t":
            body = ", ".join(f"{a} ({y})" for a, y in items)
            return body if not post else body[:-1] + f", {post})"
        body = "; ".join(f"{a}, {y}" for a, y in items)
        return "(" + (pre.strip() + " " if pre.strip() else "") + body + (f", {post}" if post else "") + ")"
    src = re.sub(r"\\cite(t|p)(?:\[([^\]]*)\])?(?:\[([^\]]*)\])?\{([^}]+)\}", cite, src)
    # Word shows no LaTeX equation numbers and pandoc drops \tag, so each labelled equation gets its
    # number written at the end of its line (before the next \\ or the end of the environment)
    while True:
        m = re.search(r"\\label\{(eq:[^}]+)\}", src)
        if not m:
            break
        num = labels[m.group(1)]
        src = src[:m.start()] + src[m.end():]
        end = re.search(r"\\\\|\\end\{(?:equation|align)\*?\}", src[m.start():])
        pos = m.start() + end.start()
        src = src[:pos] + r"\qquad\mathrm{(%s)}" % num + src[pos:]
    src = re.sub(r"\\eqref\{([^}]+)\}", lambda m: "(%s)" % labels[m.group(1)], src)
    src = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels[m.group(1)], src)
    assert not re.search(r"\\cite[tp]|\\eqref|\\ref\{", src)
    return src


# Word copies: pandoc reads the flattened LaTeX (macros from \newcommand are expanded by pandoc)
for stem in ("manuscript_blinded", "title_page"):
    src = open(os.path.join(out, stem + ".tex"), encoding="utf-8").read()
    src = resolve(src, *aux_maps(os.path.join(build, stem + ".aux")))
    # the template's title command wraps the title in a spacing environment that pandoc prints as "1.15"
    src = src.replace(r"\begin{spacing}{1.15}", "").replace(r"\end{spacing}", "")
    # pandoc reads "\vskip 5 pt" as a skip of 5 followed by the word "pt"
    src = re.sub(r"\\vskip\s*[0-9.]+\s*pt", "", src)
    # run-in \paragraph headings stay bold text, so --number-sections numbers only real sections
    src = re.sub(r"\\paragraph\{([^}]*)\}", r"\\textbf{\1} ", src)
    # pandoc prints thebibliography's width argument and no heading: give the list a plain
    # References heading and one paragraph per entry
    src = re.sub(r"\\begin\{thebibliography\}\{[^}]*\}", r"\\section*{References}", src)
    src = src.replace(r"\end{thebibliography}", "")
    src = re.sub(r"\\bibitem(?:\[[^\]]*\])?\{[^}]*\}\s*", "\n\n", src)
    # pandoc cannot read the template's \\makeatletter block, titlesec setup or picture-based logo,
    # and none of them changes the text, so they are dropped from the copy pandoc reads
    src = re.sub(r"\\makeatletter.*?\\makeatother\n", "", src, flags=re.S)
    src = re.sub(r"\\titleformat\{[^\n]*\n", "", src)
    src = re.sub(r"\\providecommand\{\\logothailstat\}.*?End No Change\t1", "", src, flags=re.S)
    src = re.sub(r"\\DeclareMathOperator\{\\arcsec\}[^\n]*\n", "", src)
    src = src.replace(r"{\fontsize{11pt}{11pt}\textbf{", r"{\textbf{")
    # the template defines pf with no end argument (LaTeX then takes the next blank line as the end
    # code); pandoc needs both arguments
    src, k = re.subn(r"\\newenvironment\{pf\}\s*\{\{\\noindent\s*\\textrm\{\\textbf\{Proof:\}\}\}~~\}",
                     r"\\newenvironment{pf}{\\noindent\\textbf{Proof:}~~}{}", src)
    assert k == 1, "pf definition not found"
    for pat in (r"\makeatletter", r"\titleformat", r"\logothailstat}", r"\arcsec", r"\fontsize{11pt}"):
        assert pat not in src, pat
    tmp = os.path.join(out, "_pandoc_" + stem + ".tex")
    open(tmp, "w", encoding="utf-8").write(src)
    subprocess.run(["pandoc", tmp, "-f", "latex", "-t", "docx", "--number-sections", "--resource-path", out,
                    "-o", os.path.join(out, stem + ".docx")], check=True)
    os.remove(tmp)
print("wrote", sorted(os.listdir(out)))
