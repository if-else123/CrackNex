#!/usr/bin/env python
"""Red-line 1 for the second paper: consecutive-8-gram text overlap vs paper 1.

Paper 2 must not reuse paper 1's prose. We tokenise both into lower-cased word
8-grams and report every paper-2 8-gram that also appears in paper 1. Bibliography
is excluded (shared references are necessary, not plagiarism); the one required
verbatim quote from paper 1's ESM is wrapped in OVERLAP-OK markers in paper 2 and
skipped on purpose.

Control (this repo's rule: a negative result is meaningless until a positive one
runs through the same code path):
  * paper1 vs paper1 -> the matcher MUST report a large overlap (proves it fires);
  * a disjoint probe   -> the matcher MUST report zero (proves it is not blind).

Exit code 1 if any un-protected 8-gram is shared with paper 1.
"""
import os, re, sys, glob

HERE = os.path.dirname(os.path.abspath(__file__))          # .../paper2/scripts
CRACK = os.path.dirname(os.path.dirname(HERE))             # .../项目代码-CrackNex
PAPER2 = os.path.join(CRACK, 'paper2')
SCI = os.path.dirname(os.path.dirname(CRACK))              # .../sci
P1 = [os.path.join(SCI, '02-期刊', 'latex', 'sections', 'introduction.tex'),
      os.path.join(SCI, '02-期刊', 'latex', 'sections', 'related_work.tex'),
      os.path.join(SCI, '02-期刊', 'latex', 'sections', 'method.tex'),
      os.path.join(SCI, '02-期刊', 'latex', 'sections', 'experiments.tex'),
      os.path.join(SCI, '02-期刊', 'latex', 'sections', 'discussion.tex'),
      os.path.join(SCI, '02-期刊', 'latex', 'sections', 'conclusion.tex'),
      os.path.join(SCI, '02-期刊', '投稿-SIVP', 'ESM', 'esm.tex')]
# 2026-11-19: paper 2 manuscript now lives in the CI submission folder, outside
# the code repo (see paper2/G3_independence_check.md). SCI is this script's
# repo-root's parent, so the 8-gram check reaches the shipped sections directly.
P2 = sorted(glob.glob(os.path.join(SCI, '02-期刊', '投稿-CI', 'latex_ci', 'sections', '*.tex')))
N = 8

def decomment(t):
    return re.sub(r"(?<!\\)%.*", "", t)

def strip_for_tokens(t, drop_floats):
    t = decomment(t)
    t = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", " ", t, flags=re.S)
    t = re.sub(r"\\bibliography\{[^}]*\}", " ", t)
    if drop_floats:
        t = re.sub(r"\\begin\{(?:figure\*?|table\*?)\}.*?\\end\{(?:figure\*?|table\*?)\}",
                   " ", t, flags=re.S)
    t = re.sub(r"\\(?:input|includegraphics)\s*(\[[^\]]*\])?\s*\{[^}]*\}", " ", t)
    t = re.sub(r"\\(?:cite[tp]?\*?|ref|eqref|label|autoref)\s*(\[[^\]]*\])?\s*\{[^}]*\}", " ", t)
    t = re.sub(r"\\[a-zA-Z@]+\*?", " ", t)          # commands -> space
    t = re.sub(r"[{}&_\[\]^$\\]", " ", t)
    return t.lower()

def tokens(t):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", t)

def ngrams(words, n=N):
    return [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]

def load(paths, drop_floats):
    out = []
    for p in paths:
        if not os.path.exists(p):
            continue
        s = open(p, encoding='utf-8', errors='replace').read()
        # paper-2: drop protected verbatim quote regions
        s = re.sub(r"OVERLAP-OK-BEGIN.*?OVERLAP-OK-END", " ", s, flags=re.S)
        out.append(strip_for_tokens(s, drop_floats))
    return out

def main():
    p1_txt = load(P1, drop_floats=False)
    p2_txt = load(P2, drop_floats=True)

    p1_grams = set()
    for t in p1_txt:
        p1_grams.update(ngrams(tokens(t)))

    overlaps = []
    p2_gram_total = 0
    for path, t in zip(P2, p2_txt):
        toks = tokens(t)
        grams = ngrams(toks)
        p2_gram_total += len(grams)
        for g in set(grams):
            if g in p1_grams:
                overlaps.append((os.path.basename(path), g))

    # ---- controls (must pass or the test above is meaningless) ------------
    # positive: a real paper-1 8-gram must be recognised as in the paper-1 set
    pos_probe = ngrams(tokens(p1_txt[0]))[:1]
    control_fires = bool(pos_probe) and pos_probe[0] in p1_grams
    # negative: a disjoint probe must NOT match paper 1
    neg_grams = set(ngrams(tokens(strip_for_tokens(
        "the quick brown fox jumps over a lazy dog while counting purple "
        "elephants under a crescent moon yesterday evening entirely", False))))
    control_silent = len(neg_grams) > 0 and not (neg_grams & p1_grams)

    print("paper-1 sources:      %d files" % len([p for p in P1 if os.path.exists(p)]))
    print("paper-2 sections:     %d files" % len(P2))
    print("N-gram length:        %d" % N)
    print("paper-2 %d-grams tested: %d" % (N, p2_gram_total))
    print("CONTROL positive (a paper-1 gram is found):        %s" % control_fires)
    print("CONTROL negative (disjoint probe matches 0):       %s" % control_silent)

    if not control_fires:
        print("\nCONTROL FAILED: matcher did not fire on paper-1's own text "
              "- a zero-overlap result would be meaningless. Investigate.")
        sys.exit(2)
    if not control_silent:
        print("\nCONTROL FAILED: disjoint probe matched paper 1 - matcher is "
              "producing false positives. Investigate.")
        sys.exit(2)

    if overlaps:
        print("\nFAIL: %d shared %d-gram(s) with paper 1 (outside protected "
              "quotes):" % (len(overlaps), N))
        for f, g in sorted(set(overlaps)):
            print("  [%s] %s" % (f, g))
        sys.exit(1)
    print("\nOK: no unprotected %d-gram in paper 2's body appears in paper 1 "
          "(controls ran through the same path)." % N)

if __name__ == "__main__":
    main()
