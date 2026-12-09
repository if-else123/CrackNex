# -*- coding: utf-8 -*-
"""记录有效更新次数（专利权1特征的正式实现，替代人工grep）。

从各训练日志统计守卫跳批次数（train_ablation.py 的 'NaN/Inf detected, skip this batch'），
结合 train_config.json 的名义更新预算，计算每一变体的有效更新次数，
连同日志路径与日志 sha256 写入 provenance JSON。

用法: python paper_scripts/record_effective_updates.py
输出: outdir/ablation_6k/effective_updates_provenance.json（gitignored，不入公开仓库）
"""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_MSG = "NaN/Inf detected, skip this batch"
NOMINAL_DEFAULT = 6000  # 6k 档；有 train_config.json 时以 episode 字段为准

# 规范日志位置（run 目录内为正式件；ablation_scripts 顶层 .bak 为旧副本，不采）
LOG_GLOBS = [
    ("ablation_scripts/b_run/logs", r"^(?P<var>[A-E])_(?P<ds>DeepCrack|CrackForest)_seed(?P<seed>\d+)\.txt$"),
    ("ablation_scripts/apprime_run/logs", r"^APRIME_(?P<ds>DeepCrack|CrackForest)_seed(?P<seed>\d+)\.txt$"),
    ("ablation_scripts/g_run/logs", r"^G_(?P<ds>DeepCrack|CrackForest)_seed(?P<seed>\d+)\.txt$"),
    ("ablation_scripts/h_run/logs", r"^H_(?P<ds>DeepCrack|CrackForest)_seed(?P<seed>\d+)\.txt$"),
    ("ablation_scripts/lcsd_run/logs", r"^(?P<var>A'|A|D|E|H)_LCSD_seed(?P<seed>\d+)\.txt$"),
]
VAR_FIX = {"APRIME": "A_prime", "A'": "A_prime"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    entries = []
    for subdir, pattern in LOG_GLOBS:
        d = ROOT / subdir
        if not d.is_dir():
            continue
        rx = re.compile(pattern)
        for log in sorted(d.iterdir()):
            m = rx.match(log.name)
            if not m:
                continue
            g = m.groupdict()
            var = VAR_FIX.get(g.get("var") or log.name.split("_")[0], g.get("var") or log.name.split("_")[0])
            ds = "LCSD" if "lcsd" in subdir else g["ds"]
            seed = int(g["seed"])
            text = log.read_text(encoding="utf-8", errors="replace")
            skipped = text.count(SKIP_MSG)
            cfg_path = ROOT / "outdir/ablation_6k" / ds / var / f"seed{seed}" / "train_config.json"
            nominal, cfg_src = NOMINAL_DEFAULT, "default_6k"
            if cfg_path.exists():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                nominal = int(cfg.get("episode", NOMINAL_DEFAULT))
                cfg_src = str(cfg_path.relative_to(ROOT)).replace("\\", "/")
            entries.append({
                "dataset": ds, "variant": var, "train_seed": seed,
                "nominal_updates": nominal, "skipped_batches": skipped,
                "effective_updates": nominal - skipped,
                "nominal_source": cfg_src,
                "log_path": str(log.relative_to(ROOT)).replace("\\", "/"),
                "log_sha256": sha256(log),
                "guard_message": SKIP_MSG,
                "guard_code": "train_ablation.py: loss.item() 非有限时 print 并 continue（跳批不计入更新）",
            })
    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "paper_scripts/record_effective_updates.py",
        "method": "统计训练日志中守卫跳批消息出现次数；有效更新次数 = 名义预算 - 跳批次数",
        "entries": entries,
    }
    dst = ROOT / "outdir/ablation_6k/effective_updates_provenance.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {dst.relative_to(ROOT)}: {len(entries)} entries")
    for e in entries:
        print(f"  {e['dataset']:12s} {e['variant']:8s} seed{e['train_seed']}  "
              f"nominal={e['nominal_updates']} skipped={e['skipped_batches']:3d} "
              f"effective={e['effective_updates']}")


if __name__ == "__main__":
    main()