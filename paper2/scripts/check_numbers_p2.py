#!/usr/bin/env python
"""Red-line 2 for the second paper: every number in the body must be traceable.

The manuscript forbids hand-typed results. This checks that each numeric literal
in paper 2's narrative sections appears verbatim in a generated artifact
(the four booktabs tables / the four tidy CSVs) or in a published analysis report
(P1 verdict / official anchor / summary / P2 report / P3 report). Structural
constants that are not results (k values, seed/draw counts, dataset sizes, the
crop/epoch budget, the 0.011 reconcile tolerance, the df and t critical value,
the stated resolution floor) are allow-listed.

Controls (this repo's rule: prove the checker discriminates before trusting a
pass):
  * a real result value that IS in a table -> found;
  * a near-miss value that is NOT in sources -> not found (else the check is blind).

Exit code 1 if any body number is neither allow-listed nor source-traceable.
"""
import os, re, sys, glob

HERE = os.path.dirname(os.path.abspath(__file__))          # .../paper2/scripts
CRACK = os.path.dirname(os.path.dirname(HERE))             # .../项目代码-CrackNex
P2 = os.path.join(CRACK, 'paper2')
# 2026-11-19: the manuscript (sections/*.tex) was relocated to the CI submission
# folder, outside the code repo. The generated result artifacts (tables, reports)
# still live in paper2, so SRC keeps pointing there; only the narrative BODY
# follows the manuscript.
SCI = os.path.dirname(os.path.dirname(CRACK))
MANUSCRIPT = os.path.join(SCI, '02-期刊', '投稿-CI', 'latex_ci')
BODY = sorted(glob.glob(MANUSCRIPT + '/sections/*.tex'))

# sources that legitimately carry result numbers: the four rendered tables plus
# the published analysis reports. Raw per-seed CSVs are deliberately EXCLUDED so
# a body number must match a value the reader can actually see in a table or
# report, not merely collide with one of thousands of per-episode IoUs.
SRC = (glob.glob(P2 + '/tables/tbl_*.tex')
       + glob.glob(P2 + '/results/p1/P1_verdict.md')
       + glob.glob(P2 + '/results/p1/P1_official_anchor.md')
       + glob.glob(P2 + '/results/p1/p1_summary.md')
       + glob.glob(P2 + '/results/p1/seed_variance.md')
       + glob.glob(P2 + '/results/p2/P2_report.md')
       + glob.glob(P2 + '/results/p3/P3_report.md'))

# structural constants: not results, so they need no provenance
ALLOW = {
    # counts / indices / sizes that define the design, not a measured outcome
    '0','1','2','3','4','5','6','7','8','9','10','11','12','20','41','102',
    '118','256','6000','300','237','69','0.5','0.7','0.05','0.2',
    '2.776','0.011','0.5','1.5','2.0','3.0',
}
# integers are design parameters; only decimals and negatives are result-shaped
NUM = re.compile(r'[-+]?\d+(?:\.\d+)?')

def norm(x):
    return x.lstrip('+')

def strip_body(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\begin\{(?:figure\*?|table\*?)\}.*?\\end\{(?:figure\*?|table\*?)\}",
               " ", t, flags=re.S)
    t = re.sub(r"\\(?:input|includegraphics)\s*(\[[^\]]*\])?\s*\{[^}]*\}", " ", t)
    t = re.sub(r"\\(?:cite[tp]?\*?|ref|eqref|label)\s*(\[[^\]]*\])?\s*\{[^}]*\}", " ", t)
    return t

def main():
    src_text = ""
    for p in SRC:
        if os.path.exists(p):
            src_text += open(p, encoding='utf-8', errors='replace').read() + "\n"
    src_nums = set(norm(x) for x in NUM.findall(src_text))

    # controls
    ctrl_present = norm('84.75') in src_nums           # real DeepCrack k=1 mean
    ctrl_absent = norm('84.99') not in src_nums        # fabricated near-miss
    print("CONTROL real 84.75 found:     %s" % ctrl_present)
    print("CONTROL fake 84.99 not-found: %s" % ctrl_absent)
    if not (ctrl_present and ctrl_absent):
        print("CONTROL FAILED: provenance set is not discriminating."); sys.exit(2)

    orphans, checked = [], 0
    for f in BODY:
        for m in NUM.findall(strip_body(open(f, encoding='utf-8').read())):
            n = norm(m)
            checked += 1
            if n in ALLOW or n in src_nums:
                continue
            orphans.append((os.path.basename(f), n))

    print("\nbodies checked: %d  numeric literals: %d" % (len(BODY), checked))
    print("distinct source numbers: %d" % len(src_nums))
    if orphans:
        print("\nFAIL: %d number(s) with no traceable source and not a design "
              "constant:" % len(orphans))
        for f, n in sorted(set(orphans)):
            print("  [%s] %s" % (f, n))
        sys.exit(1)
    print("\nOK: every body number is either a design constant or appears in a "
          "generated table / analysis report (controls ran through the same set).")

if __name__ == "__main__":
    main()
