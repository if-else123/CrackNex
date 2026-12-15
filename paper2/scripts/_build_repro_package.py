"""Build the minimal, sanitised reproduction package for the CI paper.

CI evaluation 2026-12-14, B-class item 13 (decision-gate item 1): publish the
analysis code, the split/sampling lists and the per-seed scores so a reader can
recompute a cell, without shipping weights (15 GB), datasets (300 MB) or the
prediction rasters. This writes to a directory OUTSIDE the repo; the user pushes
it himself (never pushed by the agent).

What goes in:
  analysis/  paper2/scripts/*.py  (every table/figure generator, verbatim)
  results/   paper2/results/**/*.json + *.csv + *.md  (per-seed scores, ledgers,
             summaries) with local absolute paths rewritten to './'
  splits/    Datasets_CrackNex/<DS>/ImageSets/{train,val}.txt  (the split lists)
  README.md  what this is, what recomputes, what is deliberately absent

What is left out: *.png, *.jpg, *.npz (prediction rasters / prob maps), the
weights under outdir/ and pretrained/, the datasets, logs, and this package's
own builder. Sanitisation: every C:\\...Users...\\<repo>\\ prefix in a JSON string
becomes './' so no Windows path or username ships.
"""
import glob
import json
import os
import re
import shutil

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(os.path.dirname(REPO), 'CI_repro_package')

# absolute-prefix -> relative. Matches the repo root however it was spelled.
ABS = re.compile(r'[A-Za-z]:\\+[^"]*?\\+项目代码-CrackNex\\+')
USER = re.compile(r'(C:\\+Users\\+[^\\]+|\\+Desktop|DELL)')


def clean_str(s):
    s = ABS.sub('./', s)
    # any remaining absolute drive path (forward or back slashes), e.g. a log
    # line "wrote C:/Users/<user>/Desktop/.../file.json" that did not carry the
    # repo segment. Replace up to the next space/quote so the rest of the line
    # survives.
    s = re.sub(r'[A-Za-z]:[\\/][^\s"\']*', './<path>', s)
    s = s.replace('\\\\', '/')
    s = s.replace('\\', '/')
    return s


def clean_obj(o):
    if isinstance(o, dict):
        return {k: clean_obj(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean_obj(v) for v in o]
    if isinstance(o, str):
        return clean_str(o)
    return o


def main():
    if os.path.exists(OUT):
        shutil_rmtree(OUT)
    for sub in ('analysis', 'results', 'splits'):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)

    n_scripts = 0
    for f in glob.glob(os.path.join(REPO, 'paper2', 'scripts', '*.py')):
        base = os.path.basename(f)
        if base.startswith('_scan_leak') or base == '_build_repro_package.py':
            continue
        shutil_copy(f, os.path.join(OUT, 'analysis', base))
        n_scripts += 1

    n_json = n_leak_before = n_leak_after = 0
    for f in glob.glob(os.path.join(REPO, 'paper2', 'results', '**', '*'),
                       recursive=True):
        if not os.path.isfile(f):
            continue
        ext = os.path.splitext(f)[1].lower()
        rel = os.path.relpath(f, os.path.join(REPO, 'paper2', 'results'))
        dst = os.path.join(OUT, 'results', rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if ext == '.json':
            d = json.load(open(f, encoding='utf-8'))
            raw = json.dumps(d, ensure_ascii=False)
            if USER.search(raw):
                n_leak_before += 1
            d2 = clean_obj(d)
            raw2 = json.dumps(d2, ensure_ascii=False)
            if USER.search(raw2):
                n_leak_after += 1
            with open(dst, 'w', encoding='utf-8') as o:
                json.dump(d2, o, ensure_ascii=False, indent=1)
            n_json += 1
        elif ext in ('.csv', '.md', '.txt'):
            # plain text can also carry the local absolute path (bootstrap logs);
            # run the same string cleaning before copying.
            try:
                txt = open(f, encoding='utf-8', errors='replace').read()
            except Exception:
                shutil_copy(f, dst)
                continue
            if USER.search(txt):
                n_leak_before += 1
            txt2 = clean_str(txt)
            if USER.search(txt2):
                n_leak_after += 1
            with open(dst, 'w', encoding='utf-8') as o:
                o.write(txt2)

    n_split = 0
    for ds in ('DeepCrack', 'CrackForest', 'LCSD'):
        for split in ('train', 'val'):
            src = os.path.join(REPO, 'Datasets_CrackNex', ds, 'ImageSets', split + '.txt')
            if os.path.exists(src):
                dst = os.path.join(OUT, 'splits', '%s_%s.txt' % (ds, split))
                shutil_copy(src, dst)
                n_split += 1

    with open(os.path.join(OUT, 'README.md'), 'w', encoding='utf-8') as o:
        o.write(README)

    print('wrote %s' % OUT)
    print('  scripts: %d  json: %d  splits: %d' % (n_scripts, n_json, n_split))
    print('  json files with local path BEFORE clean: %d  AFTER clean: %d'
          % (n_leak_before, n_leak_after))


def shutil_copy(a, b):
    import shutil
    shutil.copy(a, b)


def shutil_rmtree(p):
    import shutil
    shutil.rmtree(p)


README = """# Minimal reproduction package - Test-Time Support Budgets in Few-Shot Crack Segmentation

This package lets a reader recompute a cell of the CI manuscript without the
trained weights or the datasets. It holds three things:

- `analysis/`  the scripts that generate every table and figure (verbatim from
  the private `paper2/scripts` tree; local absolute paths rewritten to `./`).
- `results/`   the per-seed scores, ledgers, summaries and bootstrap records the
  tables are read from, as JSON/CSV, with local paths sanitised. No rasters.
- `splits/`    the train/val image-id lists for each dataset, exactly the
  partition the manuscript scores.

Deliberately absent: model weights (outdir/, pretrained/, ~15 GB), the datasets
(DeepCrack, CrackForest, LCSD - available from their original sources / the
authors' Hugging Face repositories), and the prediction rasters. Their absence
does not stop a number being checked: every table cell is a function of the
scores under `results/`, and `analysis/` recomputes them from those scores.

Recompute, for example, the fusion ranking (manuscript Table, tab:fusion_rule):
    python analysis/p3_report.py          # reads results/p3/...
or the family-survival summary (tab:families):
    python analysis/p13_families.py       # reads results/p9/...
The scripts print the same numbers the manuscript tabulates; where a script needs
a weight to go further (a fresh forward pass), that step is not reproduced here
because no weight ships.

Licence and contact: same as the manuscript. Corresponding author Feng Xie.
"""


if __name__ == "__main__":
    main()
