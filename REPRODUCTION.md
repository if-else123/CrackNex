# Reproduction package

This directory is the reproduction material for the manuscript

> **A Reproducible Ablation of CrackNex: Isolating the Load-Bearing Modules in
> Few-Shot Crack Segmentation** — submitted to *Signal, Image and Video
> Processing* (Springer).

It states what this repository contains, what it deliberately does not contain,
where the code came from, and how every table and figure in the manuscript can
be regenerated from the committed files.

---

## 1. Lineage: this is a derivative, not a from-scratch codebase

The experiment code in the top-level directories (`model/`, `dataset/`,
`util/`, `train.py`, `test.py`, `train_ablation.py`, `README.md`, `docs/`) is a
clone of the **official CrackNex repository** released by the authors of the
ICRA-2024 paper:

- Zhen Yao, Jiawei Xu, Shuhang Hou, Mooi Choo Chuah, *"CrackNex: a Few-shot
  Low-light Crack Segmentation Model Based on Retinex Theory for UAV
  Inspections"*, ICRA 2024, arXiv:2403.03063.
- Upstream source: <https://github.com/zyaocoder/CrackNex> (the first commit
  carried here is upstream's `41f000f`, 2023-08-30).

**Upstream ships no LICENSE file.** That is recorded here rather than papered
over: this snapshot is distributed for the sole purpose of documenting and
reproducing the results reported in the manuscript above, it credits the
original authors as its first commit and its `README.md` do, and anyone who
wants to reuse the base code beyond that should consult the upstream
repository first.

What is *added* on top of upstream (all of it by the manuscript's authors):

| Path | What it is |
| --- | --- |
| `ablation_scripts/` | the per-variant launch scripts for the A–H ablation grid, one directory per run, each keeping that run's log |
| `train_ablation.py`, `evaluate_all.py`, `eval_official.py`, `eval_oslsm.py`, `train_baselines.py`, `pfenet_gate1_probe.py`, `trivial_predictor_floor.py`, `count_params_report.py`, `backfill_baseline_provenance.py` | the harness: module-flagged training, multi-seed evaluation, official-checkpoint evaluation, baseline training, memory gating |
| `test_ablation.py`, `evaluate_all.py`, `eval_b6k_*.sh`, `eval_repro600_all.sh`, `eval_official.sh`, `eval_official_sync.sh`, `_official_eval_worker.py`, `diag_gate.py` | resolution-aware evaluation, the five-eval-seed sweep drivers, and the official-checkpoint evaluation workers |
| `results*/` | every landed result file (see §4) |
| `paper_scripts/` | the four scripts that regenerate the manuscript's tables and figures, plus the exact result files they read (see §5) |

---

## 1b. Commit authorship in the published history

18 of the commits reachable from `main` are upstream's (2023-08-30 onwards, from
the official repository); the rest are the manuscript authors'. The commits that
carry the experiment history were authored under the git identity that happened
to be configured on that machine when they ran — 26 as
`nick_naiyou <nick_naiyou@noreply.gitcode.com>` and 3 as `sci <sci@local>`. They
are stale local git identities, not a second contributor, and they are named as
such here rather than quietly rewritten. Rewriting an author field changes the
commit hash, and the hashes in §4 are the thing the manuscript's reproducibility
claim points at, so the history is published exactly as it was produced. The
corresponding author's real name and ORCID are on the manuscript's title page,
and the release commit `730a8c3` — together with every commit made in this
repository after it — is authored under a repository-local git identity set to
that name and student address. Deliberately, no commit count is quoted here:
the number of revisions on `main` is a property that changes every time this
document is corrected, so it would go stale the moment it was written down.

---

## 2. What is not here, and why

`.gitignore` keeps three directories out of the repository. They are not
hidden; they are simply too large and too third-party to publish here.

| Excluded | Measured size | Why, and how to get it |
| --- | --- | --- |
| `outdir/` | 15 GB | every `.pth` checkpoint the training scripts write. Reproduce them by running the commands recorded in §4; nothing in the manuscript depends on shipping them |
| `pretrained/` | 1.6 GB | Local ResNet-50 / ResNet-101 backbone files byte-identical (sha256) to the ResNet files published by CrackNex's authors in their Hugging Face release repo (https://huggingface.co/Chrisathy/CrackNex, commit d3eab2f2) — not torchvision exports (`resnet50.pth` carries 332 Sequential-style keys such as `conv1.0.weight`, not torchvision's 320-key layout; it loads into the repo model with `strict=False`, matching all 270 model keys and ignoring only the unused `layer4`/`fc`), plus the four LCSD checkpoints published by CrackNex's authors |
| `Datasets_CrackNex/` | 309 MB | DeepCrack, CrackForest and LCSD, image and mask files unchanged from their original releases, but the DeepCrack and CrackForest train/val split lists were regenerated locally by `dataset/convert_datasets.py` (train_ratio=0.8, seed=42), giving DeepCrack 429/108 (official release: 300 train / 237 test) and CrackForest 94/24 — declared in the manuscript §4.2.1/§4.2.2, so results on these two datasets are not directly comparable with published numbers under other splits (LCSD follows the authors' dataset repo https://huggingface.co/datasets/Chrisathy/LCSD, verified file-by-file against its LFS pointers; the `LCSD.zip` bundled in the model repo differs from it in exactly one validation image, LCSD_0253.jpg — the dataset-repo version is the one used here). A local snapshot `Datasets_CrackNex/LCSD.zip` (7,661,828 bytes, sha256 prefix 6c6ffb3b, dated 2026-06-28) was verified 293/293 byte-identical to the working LCSD directory including its .git remnants — a time capsule of the dataset state at that date, not the authors' bundled zip. They belong to their own authors and are not redistributed here: LCSD is linked from `README.md` (Hugging Face), DeepCrack and CrackForest are released by their original authors (Fan et al., 2020; Vendrig & Nahap, 2021) |

No file in the committed history is a weight, dataset image or log bigger than
814 KB, and the whole repository is under 3 MB — which is itself the evidence
that the 15 GB of weights never entered version control.

---

## 3. Environment

`README.md` §Requirements carries upstream's pinned environment (Python 3.7,
`torch==1.9.1+cu111`, `torchvision==0.10.1+cu111`). The added ablation harness runs on that stack with the local
`pretrained/resnet50.pth` file (see the table above); the torchvision-backed
floor baselines (fcn_resnet50 / deeplabv3_resnet50, ImageNet- and COCO-initialized)
pull torchvision weights at run time, and the OSLSM baseline uses torchvision's
own ImageNet VGG-16 weights. All runs were performed on a single consumer GPU; the device is
named explicitly in `results_baselines/_pfenet_gate1.json`
(`NVIDIA GeForce RTX 3050 Laptop GPU`, 4.0 GiB total), which is the only machine
any number in the manuscript was produced on.

---

## 4. Result files and their provenance convention

Every committed result JSON carries, in the file itself:

- `git` — the 7-character hash of the code revision that produced it,
- `command` / `eval_command` — the full command line, verbatim,
- `weight` — the checkpoint it was evaluated from,
- `training_config` / `train_config.json` — crop, episode count, seed, shot,
  learning rate, loss, and which module flags were on.

**All 16 distinct hashes recorded across the published JSONs
(`059010e`, `08e55ef`, `35fed79`, `3d936c8`, `4a53c7a`, `5ebd42d`, `660b35a`, `68c4730`,
`8e73c99`, `9fa3d7f`, `a3dbd0d`, `b1a5c94`, `cee0d74`, `d4684cf`, `f3b51a9`,
`fc54d82`) resolve to exactly one commit inside this history.** That is why the history is
published whole instead of as a squashed snapshot: a squashed tree would make
every one of those fields unresolvable, and the word "reproducible" in the
manuscript title would have no referent. No commit was rewritten, reordered or
re-authored to make this repository publishable.

Layout of the result directories:

| Directory | Content |
| --- | --- |
| `results/` | legacy crop-400 / 6000-step runs, canonical module names (`ssp`, `decomp_ssp`, `decomp_pfm_ssp`, `decomp_aspp_pfm_ssp`, `decomp_aspp_pfm`) |
| `results_reeval/` | the same checkpoints re-evaluated, kept separate so the two evaluation protocols never merge |
| `results_repro600/` | crop-256 / 600-step runs (the short-budget block) |
| `results_b6k/` | crop-256 / 6000-step runs — the manuscript's primary grid, lettered A, A′, B, C, D, E, G, H, with `seed0` and, where a second training seed exists, `seed1` |
| `results_official/` | LCSD evaluations of the checkpoints published by CrackNex's original authors |
| `results_reeval/`, `results/` … `seed{0..4}.json` | the five evaluation-seed draws behind every ± in the paper |
| `results_baselines/` | 49 JSONs: fully supervised U-Net / FCN-ResNet50 / DeepLabV3-ResNet50 (`eval_5seed.json`, `train_config.json`, five per-seed draws), the two OSLSM re-implementation heads (`eval_oslsm.json`), the trivial-predictor floors (`_floor_<DS>.json`) and the PFENet memory probe (`_pfenet_gate1.json`) |

---

## 5. Regenerating every table and figure

`paper_scripts/` is self-contained: the four generator scripts plus `data/`,
which is the exact 282-file input set the manuscript was written against. Their
relationship to the result directories above was checked file by file, by
content hash:

- **267** hash-match a committed file elsewhere in this repository exactly —
  `data/results/6k/…` is `results_b6k/…`, `data/results/baselines/…` is a subset
  of `results_baselines/…`, and most lettered `data/results/<DS>/<tag>/` rows
  match `results/` or `results_reeval/`;
- **4** match `results_official/LCSD/<tag>/summary.json` exactly but sit one
  directory deeper, under an added `seed0/` level, which is where
  `paired_tests.py` expects them;
- **10** match nothing, and are the reason the mirror is published instead of
  being replaced by a pointer: the legacy crop-400 block
  (`data/results/<DS>/{ssp,decomp_ssp,decomp_pfm_ssp,decomp_aspp_pfm_ssp,
  decomp_aspp_pfm}/seed0/summary.json`). These are the same checkpoints as
  `results/` and `results_reeval/` evaluated at **native** resolution rather
  than at 400 px — `eval_resolution.source` records that, and the means differ
  accordingly (DeepCrack `ssp`: 80.11 here against 79.79 in `results_reeval/`).
  The manuscript's legacy block reads these ten files, so they ship verbatim;
- **1**, `data/params.json` (the parameter counts behind the paper's size
  claims), exists nowhere else either.

```
cd paper_scripts
python make_deliverables.py            -> tables/ablation_table.{tex,md}
                                          figures/FigS3.eps, FigS1.eps, *.pdf/.png
python make_baseline_deliverables.py   -> tables/baseline_table.{tex,md}
                                          figures/FigS2.eps, baseline_bars_6k.*
python paired_tests.py                 # all paired evaluation-seed tests (n = 5)
python paired_tests.py --check          # also asserts the paper's t-values are covered
python trivial_predictor_floor.py --data-root ../Datasets_CrackNex/DeepCrack \
        --dataset DeepCrack --out floor.json   # needs the dataset, prints JSON
```

`make_baseline_deliverables.py` reads `../results_baselines/` for the baseline
JSONs and `data/results/6k/` for the "ours" rows. `paired_tests.py` additionally
greps the manuscript sources for the t-values it prints; that cross-check needs
the paper, which is not part of this repository, so point it there explicitly:

```
PAPER_LATEX=/path/to/manuscript/latex  python paired_tests.py --check
```

Without `PAPER_LATEX` the statistics run and the manuscript cross-check is
skipped rather than failed.

Two files differ from the author's working copies, and only in the lines that
say where to read from:

- `make_baseline_deliverables.py`: `REPO` / `BASE` (the working copy reads
  `outdir/baselines`, this copy reads the committed `results_baselines`),
- `paired_tests.py`: `LATEX` now honours a `PAPER_LATEX` environment variable.

Everything else — every aggregation, every rounding, every rendering rule — is
byte-identical to the scripts that produced the manuscript.

**Verified by running both copies side by side.** `ablation_table.tex`,
`ablation_table.md`, `baseline_table.tex` and `baseline_table.md` come out
byte-identical (the provenance footer now prints archive-relative paths, so it
no longer differs between checkouts); all 36
statistical lines of `paired_tests.py` (every mean, std, t and per-episode
difference) come out identical; and with `PAPER_LATEX` set the check reports
`paper t-ref coverage: OK (20 pair-comparisons cover all 11 unique paper
t-values)`. The figure PDFs render pixel-identically; the EPS headers carry a
creation timestamp, as any regenerated EPS does.

`tables/` and `figures/` are generated output and are gitignored; they are
recreated by the commands above.

---

## 6. Deliberate residue: absolute paths inside the result JSONs

Four committed LCSD summaries (`results_official/LCSD/*/summary.json`) and the
`_pfenet_gate1.json` / `params.json` provenance fields record absolute paths on
the author's machine, including its Windows user folder. They are left exactly
as written by the experiments. Rewriting a landed result file to make a
directory listing prettier would destroy the property §4 depends on — that
these files are what the experiments produced, unedited. Nothing else in the
repository contains a credential of any kind: every revision reachable from
`main`, this document's own correction commits included
was scanned for private-key blocks, cloud and git-hosting token shapes,
`password`/`secret`/`api_key` assignments and URLs carrying embedded
`user:pass@` credentials, with planted positive controls in the same scan, and
returns nothing.
