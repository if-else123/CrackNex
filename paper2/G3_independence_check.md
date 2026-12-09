# G3 — second-paper independence & red-line self-check

Date: 2026-11-19. Scope: the manuscript, which on 2026-11-19 was relocated out of
the code repo to `02-期刊/投稿-CI/latex_ci/` (the CI submission folder, beside the
first paper's `latex_wiley/`), plus the generated artifacts that stay in the repo
under `paper2/tables/` and `paper2/figures/`. This file records
what was checked, by which script, with what control, and the result. It is the
deliverable for task #48 and the evidence base for the cover-letter disclosures.

The four hard red lines from the second-paper plan (§10.6) are addressed in
order. Every automated check below is re-runnable and prints a PASS/FAIL plus
its own positive/negative control, so a clean result cannot come from a dead
checker.

---

## Red line ① — no text reuse from paper 1 (8-gram overlap)

Check: `paper2/scripts/check_overlap_p1.py`.

Method. Both papers are reduced to lower-cased word tokens (LaTeX commands,
citations, cross-references, comments stripped; float bodies removed from paper 2
so table captions — which are generated, not prose — do not count as reused
text). Every consecutive 8-word span of paper 2 is tested against the set of all
8-word spans of paper 1. Paper-1 sources: the six `02-期刊/latex/sections/*.tex`
plus the SIVP `ESM/esm.tex` (7 files). Bibliography excluded.

Result (2026-11-19): 7,029 paper-2 8-grams tested against paper 1 → **0
unprotected overlaps**.

Controls (same code path): a real paper-1 8-gram is recognised (positive fires);
a synthetic disjoint sentence matches nothing (negative is silent). Both true,
so the zero is a measurement, not an absence of matching.

Sanctioned exception. One verbatim sentence is required by red line ④ (the
companion ESM's "…measured for us by the official pair rather than verified on
our grid"). It is wrapped in `OVERLAP-OK-BEGIN/END` markers in
`sections/related_work.tex` and the checker skips those regions on purpose. This
is the only text paper 2 shares with paper 1, it is attributed in-line, and it is
a single quoted sentence, not a paragraph.

Not checked. The agreed bar is 8 consecutive words. We did not run a 5-gram or
bag-of-words check; shorter incidental shared technical phrasing (dataset names,
"mean IoU", "few-shot crack segmentation") is expected and not plagiarism.

---

## Red line ② — numbers only from the generator pipeline; no paper-1 tables

Two independent checks.

Provenance within the pipeline — `paper2/scripts/p4_verify.py` (run by
`p4_all.py`): regenerates every table from the per-seed JSON and reconciles each
cell against the already-published analysis. Result: **69 P2 corruption cells,
12 P3 fusion slopes, 10 P0 test-budget means, 6 seed-variance triples** all match
`P2_report.md` / `P3_report.md` / `p0a_table.csv` / `seed_variance.csv` within
0.011. A failed reconcile halts the chain before a table reaches the manuscript.

Traceability of the prose — `paper2/scripts/check_numbers_p2.py`: every numeric
literal in the six narrative sections must appear verbatim in a *rendered table*
(`tables/tbl_*.tex`) or a *published report* (`P1_verdict`, `P1_official_anchor`,
`p1_summary`, `seed_variance.md`, `P2_report`, `P3_report`), or be a declared
design constant (k values, seed/draw counts, dataset sizes, the 256 crop / 6000
epoch budget, the 0.011 tolerance, df and the stated ~0.7 resolution floor). Raw
per-seed CSVs are deliberately excluded so a number cannot pass by colliding with
one of thousands of per-episode IoUs. Result (2026-11-19): **132 body literals,
0 untraceable**. Controls: real value 84.75 found; fabricated 84.99 correctly not
found.

First paper's `tables/*.tex` do not enter paper 2. The only `\input{...}` in the
manuscript are the four paper-2-generated `tables/tbl_*.tex`.

Method statement present verbatim in `sections/method.tex`: "**no new training is
performed in this study**", and the models are described as reused configurations
and weights from the companion.

---

## Red line ③ — citability of the companion study

The companion (first paper) has no citable public version (submitted to SIVP, under
review). Handling in this manuscript:
- cited as `@misc{lin2026ablation}`, "Under review", pointing to the public code
  and `REPRODUCTION.md` (github.com/if-else123/CrackNex);
- every reuse of its weights is framed as reusing a documented configuration, not
  as comparing against a published result;
- a DOI is to be added at camera-ready once the SIVP version is online (tracked as
  a pre-submission TODO below);
- the cover letter must disclose the companion relationship (TODO below).

External citations verified on 2026-11-19 against a primary record, written into
`references.bib` from the fetched fields, not from memory:
- PFENet++ 10.1109/TPAMI.2023.3329725; RPMG-FSS 10.1109/TCSVT.2023.3265075;
  DPNet 10.1016/j.knosys.2025.113733; CrackFSS arXiv 2601.13059; shot-sensitivity
  arXiv 2207.03398; DenseGP arXiv 2110.03674; infra-defect arXiv 2510.05266;
  CrackForest Shi et al. 10.1109/TITS.2016.2552248.
- Caught by verification, then discarded: two CrackForest DOIs recalled from
  memory both 404 on Crossref; the correct T-ITS 2016 record was fetched and used
  instead. No unverifiable citation was kept.
- DPNet: re-checked 2026-11-19. The DOI resolves over the open network (so it is
  not geo-blocked), but ScienceDirect serves an anti-robot CAPTCHA to this exit
  IP and to the user's proxy IP alike, and we do not defeat CAPTCHAs. The open
  APIs (Semantic Scholar, OpenAlex) return the verified bibliographic record —
  Chen, Zhao, Cao, Zou, Liu; Knowledge-Based Systems 323:113733, 2025, which
  matches the `chen2025dpnet` entry exactly — but Elsevier has not deposited the
  abstract text there, so the abstract itself is still unobtained. The title
  ("DPNet: A dual prototype few-shot semantic segmentation network for crack
  detection") confirms it is an architecture/method paper, i.e. a different axis
  from this measurement study, which is precisely what the "cited for positioning
  only, no reliability judgement" boundary needs. Not a blocker.
- Novelty is bounded honestly: the closest-work check covered open bibliographic
  interfaces (arXiv, OpenAlex, Crossref reverse-citations) but not the
  subscription databases, so we say "to our knowledge" and name that boundary.
  A personal proxy does not change this: WoS/Scopus/IEEE full access needs an
  institutional subscription (campus/library login), not a foreign IP.

---

## Red line ④ — no "beat paper 1", no "first to notice more-supports stability"

- Introduction and Results state: "We make no claim to outperform any published
  few-shot crack method, and no claim that more supports make a segmenter more
  stable"; the Related-Work and Discussion bound novelty to the train/test
  decomposition + seed replication + dataset×rule sign result, explicitly against
  the known classification shot-sensitivity precedent.
- The companion's own limitation is carried verbatim (the OVERLAP-OK quote), and
  the present study is framed as filling that limitation, not contradicting or
  surpassing the companion's architecture conclusions.
- Discussion "What our results do not license" names four misreadings we reject
  (not a leaderboard; not an argument about five-shot; not a judgment of
  annotators; not a stability claim).

---

## Compile / format gates — `02-期刊/投稿-CI/latex_ci/build.py`

Recipe proven on the companion sandbox: `pdflatex → strip class wileyNJD-Chicago
\bibstyle from .aux → bibtex → pdflatex → pdflatex`.

Result (2026-11-19, current): PDF **10 pages**; body (narrative only, float
captions excluded) **6,691 words** within the 5,000–15,000 window; abstract
**195** ≤ 200; keywords **8** ≤ 10; bibtex rc 0; both pdflatex passes rc 0; **0
undefined references, 0 undefined citations**. Template:
`\documentclass[ASNA,twocolumn]{USG}`, `secnumdepth=2`, superscript citations,
cross-column floats pinned `[!t]`.

### Front matter (title page) — defect found and fixed this round

The earlier gate reported "9 pages / OK" while the PDF had **no title page at
all**: USG.cls prints title/authors/keywords/abstract only inside `\maketitle`,
which `main.tex` never called (the companion sandbox shared this omission), and
the word/abstract counters read `main.tex` text rather than the PDF, so they
could not see the missing page. Caught only by opening the real `main.pdf`.

Fix, verified on the rendered page 1 (now shows the title, the three authors in
paper-1 order, the affiliation, the Correspondence line, keywords and the
abstract):
- `main.tex`: added `\maketitle`; author roster set to three names matching the
  SIVP paper (Ze-Xuan Lin, Runhe Qiu, Feng Xie); `\authormark` → `LIN \textsc{et
  al.}`; `\corres` → **Feng Xie (xiefeng@sandau.edu.cn)**, the documented
  corresponding author of paper 1.
- `USG.cls` (our local copy): guarded the three production graphics the title
  path pulls but that are absent here — `Wiley_logo.eps`, `allergy.eps` (a wrong
  journal's placeholder) and `images/openaccess` — each wrapped in
  `\IfFileExists{...}{...}{}`, and made the journal/volume/DOI footer strip print
  only when `\@journal` is non-empty (so a submission shows a clean page number
  instead of `https://doi.org/` with no DOI). Production behaviour is unchanged
  if those fields/logos are ever supplied.
- `build.py`: added a front-matter gate — `main.tex` must contain `\maketitle`
  and must not still carry the `[TODO corresponding-author email]` placeholder.
  Control-checked: the gate passes on the current file and fires when
  `\maketitle` is removed.

Still an intentional user/PI placeholder visible on the title page: the Funding
line `[TODO funding statement, or omit.]`.

---

## Open items before submission (not blockers for the draft)

Resolved this round: corresponding author = Feng Xie (xiefeng@sandau.edu.cn),
mirroring paper 1; author roster set to the same three names as paper 1.

User-only (cannot be inferred): ORCID, funding statement, CRediT roles,
conflict-of-interest, the SIVP manuscript number for the cover letter, and the
school's warning-list / ESCI-recognition checks.

Institutional access needed: the IEEE Xplore / ScienceDirect / Web of Science
sweep that would turn the "to our knowledge" novelty claim into a firm one (a
personal proxy does not substitute for a subscription). DPNet's abstract is not
required for the manuscript as scoped.

Placeholder markers left in `main.tex`: `[TODO funding statement, or omit.]`
(the corresponding-email placeholder is now filled).

## Files produced this round
- `02-期刊/投稿-CI/latex_ci/` (relocated here from `paper2/latex_ci/` on
  2026-11-19; the old repo copy was fully deleted — zero duplication):
  `main.tex`, `references.bib`, `build.py`, `sections/`
  (6 files), plus copied `USG.cls`/styles/`Fonts`, `tables/tbl_*.tex`,
  `figures/fig_*.pdf`. The two red-line checkers in `paper2/scripts/` were
  repointed to the new path (result tables/reports still read from `paper2/`)
  and re-run green.
- `02-期刊/投稿-CI/`: Word toolchain for the corresponding author —
  `_make_word.py` (renders the compiled manuscript to an editable
  `Manuscript_CI.docx`, reading only `latex_ci/` sources), `_verify_word.py`
  (reads the saved docx back: 0 LaTeX leaks, all 132 source decimals present,
  4 tables / 4 images / 14 references). Figures rasterised to PNG under
  `latex_ci/figures/_png/` (build product, regenerable).
- `paper2/scripts/`: `check_overlap_p1.py`, `check_numbers_p2.py` (new);
  `p4_*.py` unchanged and re-run green.
- One-off fetch helpers (`_fetch2.py`, `_fetch_bib_records.py`,
  `_fetch_dpnet_abstract.py`, `_find_crackforest.py`) archived to
  `07-杂项/第二篇-临时脚本/` (kept, not deleted).
- No git actions: nothing staged, nothing committed, neither remote touched.

## 2026-11-19 follow-up (front/back matter, after review feedback)
- **Funding placeholder removed**: the template prints `\fundingInfo` on the
  *title page* (cls line 1490, above Keywords), so `[TODO funding statement, or
  omit.]` was rendering in the shipped PDF/Word. Per the author's "no funding",
  the whole `\fundingInfo{...}` line was deleted (comment left). Nothing to
  verify against — it is the absence of a claim, not a claim.
- **COI added**: `\coninterest` is defined in `USG.cls` but never typeset in this
  ASNA variant (dead macro). Used an explicit `\section*{Conflicts of interest}`
  with the standard "The authors declare no conflicts of interest." Confirmed on
  the real PDF: renders as back-matter heading `CONFLICTS OF INTEREST` directly
  before the reference list.
- **New build gate**: `build.py` now runs `pdftotext` on the produced PDF and
  fails on a surviving `TODO`/`??` — the source-only word/keyword counters could
  not see the title-page placeholder (the exact blind spot that let it ship).
  Positive control run: the check fires on a `TODO` sample. Rebuild stayed
  10 pages / 6691 / 195 / 8; red-line checkers unaffected and re-run green.
- **Open (author's call, NOT done unilaterally)**: (a) disclosure that a
  companion ablation study (the SIVP paper) is under review — paper 2 reuses its
  weights and says "no new training", and the code repo is already public, so a
  one-line cover-letter note is cheap insurance; it does NOT need the SIVP
  manuscript number. (b) G2 formal novelty verdict still needs WoS/Scopus/IEEE
  institutional access; the open-library pre-check stands as the interim
  position and is reported as such, not as "clean".

## 2026-11-19 cover letter + Word funding fix

- **Cover letter drafted** (item (a) above, now done):
  `02-期刊/投稿-CI/CoverLetter/cover_letter.{tex,txt,pdf}`, modelled on the
  companion's letter. Plain one-page letter, no headings/bullets, signed by Feng
  Xie on behalf of Ze-Xuan Lin and Runhe Qiu. Every number is taken verbatim from
  the manuscript's own abstract/results/conclusion (the LCSD `-0.41 -> +3.66`
  fusion flip, seed spread `0.14--0.35` vs `2.91`, the two-IoU mask effect), plus
  the public-repo sentence and the one-line companion disclosure required by red
  line 3 ("a controlled ablation of the same architecture, currently under review
  at SIVP ... performs no new training ... shares no prose text") — the disclosure
  does NOT carry the SIVP manuscript number, per the note above. `.txt` is the
  Editorial-Manager paste version. PDF verified on the real artifact: 1 page, key
  phrases present, no `TODO`, no `??`.
- **Word funding bug fixed**: `latex_ci/main.tex` had a commented-out
  `\fundingInfo{...}` line; `_make_word.py`'s `grab('fundingInfo')` matched the
  comment and printed an empty "Funding:" label that the real PDF does not carry
  (USG.cls only prints it for a live macro). Fix: strip unescaped `%...` comment
  tails from `main` before the front-matter grabs. Regenerated, re-verified
  (`_verify_word.py`: leak PASS, 132/132 decimals, 4 tables / 4 figures / 14 refs)
  and re-checked on the saved file (no `TODO`, no `Funding:`, COI present). The
  consolidated single `Manuscript_CI.docx` replaces the old stale copy and the
  temporary `_v2`; `Manuscript_CI_v2.docx` deleted.

### Supervisor package for paper 2 (mirrors paper 1's 08 / 09)

Built `02-期刊/投稿-CI/给导师审核包/` on the paper-1 precedent
(`02-期刊/给导师审核包/08_Cover_Letter_林泽轩.pdf` and
`09_合订版与源码_林泽轩.zip`):

- `08_Cover_Letter_林泽轩.pdf` — byte copy of `CoverLetter/cover_letter.pdf`
  (sha256 verified equal; 1 page).
- `09_合订版与源码_林泽轩.zip` (+ its unzipped sibling folder `..._给老师/`) —
  37 entries: root reading PDF `CI_正文_林泽轩.pdf` (sha256 verified byte-equal
  to `latex_ci/main.pdf`, the build.py product), Chinese `请先看_怎么打开.txt`, and
  `latex/` = clean source (main.tex, references.bib, the pre-generated
  unsrtnat `main.bbl`, sections/, tables/tbl_*.tex, figures/fig_*.pdf, USG.cls +
  all .sty/.bst + Fonts/, build.py). Build junk excluded (`main.aux/log/blg/pag`,
  `figures/_png`). Chinese entry names carry the UTF-8 flag (verified) so
  Explorer extraction is not garbled.
- Paper 2 has **no ESM**, so paper 1's "combine manuscript + supplement"
  (merge.tex/pdfpages) does not apply: the "合订" is the single manuscript PDF;
  no supplementary file was invented to match the format.
- Compile instructions in the note are **measured, not guessed**. The naive
  4-step `pdflatex→bibtex→…` is WRONG for this manuscript: USG.cls injects a
  `wileyNJD-Chicago` \bibstyle into the aux ahead of our `unsrtnat`, so a plain
  bibtex run re-renders the reference list in Wiley author–date form (double
  commas, quoted titles) — confirmed by diffing that PDF's References page against
  the shipped one. The note therefore gives three verified paths: (A) `python
  build.py`, which strips that aux line and reproduces the shipped PDF; (B) the
  manual aux-strip + bibtex recipe build.py performs; (C) keep the shipped
  `main.bbl` and run **pdfLaTeX twice without bibtex** — verified to yield 10 pp,
  0 undefined refs, numbered list. Overleaf caveat (don't auto-run BibTeX) is
  stated. No manuscript file was modified to build this package.

## 2026-11-25 title shortened (corresponding author's call)

- The professor asked to delete the second line of the title. `main.tex` `\title`
  is now **Test-Time Support Budgets in Few-Shot Crack Segmentation** (was: "…Do
  Not Transfer Across Recipe, Fusion Rule, or Random Seed"); the running-head
  `\titlemark` already carried this short form, so head and title now match. Only
  the `\title{}` line changed — abstract, sections, tables, figures and the COI
  block are untouched; the removed clause is still stated in the abstract/results.
- Rebuilt via `build.py`: still **10 pp / body 6691 / abstract 195 / keywords 8**,
  0 fatal, 0 undefined; page-1 PDF text re-checked (short title present, old tail
  absent).
- Ripple refreshed to every derived artifact: `CoverLetter/cover_letter.{tex,txt}`
  now cite the short title (recompiled, still 1 page); `Manuscript_CI.docx`
  regenerated (`_verify_word.py` leak PASS, MISSING NONE, title line = short); the
  `给导师审核包` 08 PDF, root `CI_正文_林泽轩.pdf`, `latex/` (incl. `main.tex`/
  `main.bbl`/`main.pdf`) and the `09` zip are all rebuilt, with root-PDF == build
  and `latex/main.tex` re-scanned to confirm the old tail is gone.
- Caught during the refresh: a **stale** (2026-11-19, pre-title-change) Word copy
  had slipped into the staging folder and would have shipped inside the source zip;
  removed it — the `09` zip is exactly {root reading PDF, 请先看.txt, latex/}, 37
  entries, no docx (the editable Word is delivered separately).



