#!/usr/bin/env python
"""Run the whole P4 artifact chain in order and stop if the gate fails.

  p4_aggregate  -> paper2/tables/p4_{cells,summary,paired,slopes}.csv
  p4_costs      -> paper2/results/p4/cost_summary.json
  p4_verify     -> reconcile the CSVs against P2_report.md, P3_report.md,
                   p0a_table.csv and seed_variance.csv (the published artifacts)
  p4_tables     -> paper2/tables/tbl_*.tex
  p4_figures    -> paper2/figures/fig_*.pdf (+ .png preview)

If p4_verify exits non-zero the tables/figures are NOT regenerated, so a stale
or wrong number can never silently reach the manuscript. Re-run after any new
cell lands. Zero training: this only reads existing result JSON.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(script):
    print('\n=== %s ===' % script)
    r = subprocess.run([PY, os.path.join(HERE, script)], cwd=HERE)
    return r.returncode


def main():
    # Refresh every report whose intervals are reconciled downstream. These read
    # existing JSON only; none performs training or evaluation.
    for script in ('p1_summary.py', 'p1_verdict.py', 'p1_official_anchor.py',
                   'p2_report.py', 'p3_report.py'):
        if run(script) != 0:
            sys.exit('%s failed' % script)
    if run('p4_aggregate.py') != 0:
        sys.exit('aggregate failed')
    if run('p4_costs.py') != 0:
        sys.exit('cost summary failed')
    if run('p4_verify.py') != 0:
        sys.exit('VERIFY FAILED - tables/figures not regenerated')
    if run('p4_tables.py') != 0:
        sys.exit('tables failed')
    if run('p4_figures.py') != 0:
        sys.exit('figures failed')
    print('\nP4 artifacts regenerated and gated.')


if __name__ == '__main__':
    main()
