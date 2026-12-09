# -*- coding: utf-8 -*-
"""承重性判定与裁剪推理配置生成（专利权1末段特征的正式实现）。

输入（全部为已落地产物，不重训不重评）:
  paper_scripts/data/results/6k/<DS>/<tag>/seed0/summary.json   逐评测种子 mIoU + 模块开关
  paper_scripts/data/params.json                              键集异或分离后的可训练参数量
  outdir/ablation_6k/effective_updates_provenance.json        有效更新次数（record_effective_updates.py 产物）
  results_baselines/_floor_<DS>.json                          常量背景预测器下限（如有）

程序:
  1) 下限校验: 均值低于同口径常量背景预测器的变体标记为通道异常，不参与判定;
  2) 模块证据: 按单开关配对变体逐评测种子相减，均值差与两变体标准差比较;
     参与比较两变体有效更新次数之差超过名义预算 1% 时记入判定依据（预算失配标注）;
  3) 裁剪配置: 在全模块结构上剔除"非承重且启用增加可训练参数量"的模块，
     保留不改变参数量的模块（SSP）;
  4) 按目标数据集选择: 裁剪候选与全模块结构在该数据集上均有实测时，
     取实测均值较高者下发（避免跨场景错选，权7）;
  5) 输出含开关组合、判定证据、输入文件哈希的配置文件。

用法: python paper_scripts/generate_pruned_config.py
输出: outdir/ablation_6k/pruned_configs.json（gitignored，不入公开仓库）
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "paper_scripts/data/results/6k"
PARAMS = ROOT / "paper_scripts/data/params.json"
PROV = ROOT / "outdir/ablation_6k/effective_updates_provenance.json"
FLOOR_DIR = ROOT / "results_baselines"
OUT = ROOT / "outdir/ablation_6k/pruned_configs.json"

TAG_TO_LETTER = {
    "ssp": "A", "A": "A", "A_prime": "A_prime", "baseline": "A_prime",
    "decomp_ssp": "B", "B": "B", "decomp_pfm_ssp": "C", "C": "C",
    "decomp_aspp_pfm_ssp": "D", "D": "D", "decomp_aspp_pfm": "E", "E": "E",
    "decomp_aspp_pfm_ssp_ia": "G", "G": "G", "aspp_ssp": "H", "H": "H",
}
# 模块 -> (启用变体, 基线变体)；PFM 按说明书口径与 A 联合判定（C 同时含 Decomp+PFM）
MODULE_PAIRS = {"ASPP": ("H", "A"), "Decomp": ("B", "A"), "PFM": ("C", "A"),
                "SSP": ("A", "A_prime"), "IA_PFM": ("G", "D")}
# 模块 -> 参数量增量证据变体对（仅相差该模块开关）
PARAM_DELTA_PAIRS = {"ASPP": ("H", "A"), "Decomp": ("B", "A"), "PFM": ("C", "B"),
                     "SSP": ("A", "A_prime"), "IA_PFM": ("G", "D")}
MODULE_FLAG = {"ASPP": "no_aspp", "Decomp": "no_decomp", "PFM": "no_pfm",
               "SSP": "no_ssp", "IA_PFM": "ia_pfm"}
BUDGET_MISMATCH_RATIO = 0.01


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(ds, prov):
    variants = {}
    d = DATA / ds
    if not d.is_dir():
        return variants
    for tag_dir in sorted(d.iterdir()):
        letter = TAG_TO_LETTER.get(tag_dir.name)
        f = tag_dir / "seed0/summary.json"
        if letter is None or not f.exists():
            continue
        s = json.loads(f.read_text(encoding="utf-8"))
        eff = [e["effective_updates"] for e in prov["entries"]
               if e["dataset"] == ds and e["variant"] == letter and e["train_seed"] == 0]
        variants[letter] = {
            "per_seed_miou": s["per_seed_miou"], "mean_miou": s["mean_miou"],
            "std_miou": s["std_miou"], "flags": s["flags"],
            "effective_updates": eff[0] if eff else None,
            "summary_path": str(f.relative_to(ROOT)).replace("\\", "/"),
            "summary_sha256": sha256(f),
        }
    return variants


def paired_diff(x, y):
    """同一评测种子逐对相减（种子列表按 summary.json 顺序对齐）。"""
    ds = [a - b for a, b in zip(x["per_seed_miou"], y["per_seed_miou"])]
    mean = sum(ds) / len(ds)
    var = sum((v - mean) ** 2 for v in ds) / (len(ds) - 1)
    return {"per_seed_diff": [round(v, 4) for v in ds], "mean_diff": round(mean, 4),
            "std_diff": round(var ** 0.5, 4), "n_seeds": len(ds)}


def main():
    prov = json.loads(PROV.read_text(encoding="utf-8"))
    params = json.loads(PARAMS.read_text(encoding="utf-8"))["variants"]
    inputs = {"params_json": str(PARAMS.relative_to(ROOT)).replace("\\", "/"),
              "params_sha256": sha256(PARAMS),
              "provenance_json": str(PROV.relative_to(ROOT)).replace("\\", "/"),
              "provenance_sha256": sha256(PROV)}
    datasets = {}
    for ds in ["DeepCrack", "CrackForest", "LCSD"]:
        V = load_dataset(ds, prov)
        if not V:
            continue
        # 1) 下限校验
        floor_f = FLOOR_DIR / f"_floor_{ds}.json"
        floor = None
        if floor_f.exists():
            floor = json.loads(floor_f.read_text(encoding="utf-8"))["all_background_miou_pooled"]
        anomalous = []
        for letter, v in V.items():
            v["below_floor"] = (floor is not None and v["mean_miou"] <= floor)
            if v["below_floor"]:
                anomalous.append(letter)
        # 2) 模块证据
        evidence = {}
        for mod, (xon, xoff) in MODULE_PAIRS.items():
            if xon not in V or xoff not in V or V[xon]["below_floor"] or V[xoff]["below_floor"]:
                evidence[mod] = {"status": "no_paired_evidence_on_this_dataset"}
                continue
            pd = paired_diff(V[xon], V[xoff])
            noise = max(V[xon]["std_miou"], V[xoff]["std_miou"])
            ex, ey = V[xon]["effective_updates"], V[xoff]["effective_updates"]
            mismatch = (ex is not None and ey is not None and abs(ex - ey) > BUDGET_MISMATCH_RATIO * 6000)
            if pd["mean_diff"] > noise:
                verdict = "load_bearing"
            elif pd["mean_diff"] < -noise:
                verdict = "harmful"
            else:
                verdict = "not_load_bearing"
            evidence[mod] = {"pair": [xon, xoff], **pd, "noise_threshold": round(noise, 4),
                             "verdict": verdict, "effective_updates": [ex, ey],
                             "budget_mismatch_flag": mismatch}
        # 3) 参数量增量与裁剪开关
        deltas = {}
        for mod, (a, b) in PARAM_DELTA_PAIRS.items():
            if a in params and b in params:
                deltas[mod] = round(params[a]["params_only_M"] - params[b]["params_only_M"], 4)
        full_flags = dict(V["D"]["flags"]) if "D" in V else None
        pruned_flags, removed, kept = None, [], []
        if full_flags is not None:
            pruned_flags = dict(full_flags)
            for mod in ["Decomp", "PFM", "ASPP", "IA_PFM"]:
                ev = evidence.get(mod, {})
                adds = deltas.get(mod, 0) > 0.01
                if ev.get("verdict") in ("not_load_bearing", "harmful") and adds:
                    flag = MODULE_FLAG[mod]
                    pruned_flags[flag] = False if flag == "ia_pfm" else True
                    removed.append(mod)
                else:
                    kept.append(mod)
            if evidence.get("SSP", {}).get("verdict") is not None:
                kept.append("SSP(参数量中性，保留)")
        # 裁剪开关对应的实测变体
        pruned_letter = None
        if pruned_flags is not None:
            for letter, v in V.items():
                if all(v["flags"].get(k) == val for k, val in pruned_flags.items()
                       if k in v["flags"]) and letter != "D":
                    if {k: v["flags"][k] for k in ("no_decomp", "no_aspp", "no_pfm", "no_ssp")} == \
                       {k: pruned_flags[k] for k in ("no_decomp", "no_aspp", "no_pfm", "no_ssp")}:
                        pruned_letter = letter
                        break
        # 4) 选择候选：本数据集自产裁剪候选优先；无实测候选时回退到域内数据集
        #    生成的裁剪配置（权7：同一配置在不同目标数据集上分别核验后下发）
        datasets[ds] = {"variants": {k: {kk: vv for kk, vv in v.items() if kk != "per_seed_miou"}
                                     for k, v in V.items()},
                        "floor_all_background_miou": floor,
                        "floor_note": None if floor is not None else "该数据集未计算常量背景下限，如实记null",
                        "anomalous_variants": anomalous,
                        "module_evidence": evidence, "param_delta_M": deltas,
                        "pruned_flags": pruned_flags, "removed_modules": removed,
                        "pruned_measured_variant": pruned_letter, "selection": None}
    # 域内参考裁剪配置：取第一个在域数据集上实测匹配的裁剪变体
    ref_letter = None
    for ds in ["DeepCrack", "CrackForest"]:
        if ds in datasets and datasets[ds]["pruned_measured_variant"]:
            ref_letter = datasets[ds]["pruned_measured_variant"]
            break
    for ds, r in datasets.items():
        V = {k: v for k, v in load_dataset(ds, prov).items()}
        cand = r["pruned_measured_variant"] or ref_letter
        cand_src = "本数据集判定生成" if r["pruned_measured_variant"] else "域内数据集判定生成的裁剪配置（跨数据集核验）"
        if "D" in V and cand and cand in V:
            h, d = V[cand], V["D"]
            noise = max(h["std_miou"], d["std_miou"])
            if h["mean_miou"] >= d["mean_miou"] - noise:
                sel, why = cand, "裁剪候选实测不低于全模块结构（差值在噪声容限内或更高）"
            else:
                sel, why = "D", "全模块结构在该数据集上实测显著更高，不下发裁剪候选（避免跨场景错选）"
            r["selection"] = {"selected_variant": sel, "reason": why, "candidate_source": cand_src,
                              "candidate_variant": cand,
                              "candidate_mean_miou": h["mean_miou"], "full_mean_miou": d["mean_miou"],
                              "noise_threshold": round(noise, 4),
                              "selected_flags": V[sel]["flags"],
                              "selected_params_M": params.get(sel, {}).get("params_only_M")}
    out = {"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "generator": "paper_scripts/generate_pruned_config.py",
           "inputs": inputs, "datasets": datasets}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    for ds, r in datasets.items():
        sel = r["selection"]
        print(f"\n[{ds}] floor={r['floor_all_background_miou']}")
        for mod, ev in r["module_evidence"].items():
            if "verdict" in ev:
                print(f"  {mod:7s} {ev['pair']} mean_diff={ev['mean_diff']:+.4f} "
                      f"noise={ev['noise_threshold']:.4f} -> {ev['verdict']}"
                      f"{' [预算失配]' if ev['budget_mismatch_flag'] else ''}")
            else:
                print(f"  {mod:7s} {ev['status']}")
        if sel:
            print(f"  下发: {sel['selected_variant']}  params={sel['selected_params_M']}M  "
                  f"({sel['candidate_mean_miou']} vs {sel['full_mean_miou']}) {sel['reason']}")


if __name__ == "__main__":
    main()