# Minimal reproduction package - Test-Time Support Budgets in Few-Shot Crack Segmentation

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
