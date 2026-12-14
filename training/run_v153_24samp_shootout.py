#!/usr/bin/env python3
"""Unified Apples-to-Apples Batched 24-Sample (`12+12`) Head-to-Head Union Shootout (`v153`).

Uses our EXACT production `load_any_b8_v153_checkpoint` + `generate_batched_for_backbone(batch_mols=12)`
from `denovo_disagreement_court_v153.py` / `v152.py` (~50-75s/model on L4!) across:
  - Pre-Jq Baseline (`Base_v3_PAFT`)
  - Phase-1/2 Champions (`P1_Arm1_PAFT`, `P1_Arm4_GARL`, `P2_Stage3_Joint_GARL`, `P2_Q_Anneal_95_50`)
  - Part-2 Finalists (`E5, E7, E4, E12, E1, E3, E11, E9, E6` + `E2, E8` from J3 when available)

Outputs exact `C(N, 5)` optimal 5-backbone subset maximizing DM-58 + UNSEEN exact union, Side-2
multi-backbone convergence (`>=2bb`), composite CV, paradigm diversity, and zero-spike smoothness.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

for p in ("/content", "/content/lm", "/content/route2", "/content/training"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from denovo_disagreement_court_v152 import generate_batched_for_backbone
from denovo_disagreement_court_v153 import load_any_b8_v153_checkpoint
from run_v153_denovo_search_worker import (
    _canon_ik14_mass,
    build_merged_spec_item,
    eval_heldout_tf_nll,
    pack_spec_tensors,
    prep_single_spec,
    repair_one_edit_exact_mass,
)

MFPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@torch.no_grad()
def eval_cohort_batched(
    model, tok, scaler, kind: str, items: List[dict], dev: torch.device,
    n_cons: int, n_mer: int, batch_mols: int, th_temp: float | None,
) -> dict:
    torch.manual_seed(2026)
    np.random.seed(2026)
    is_disc = kind == "discrete"
    nll = eval_heldout_tf_nll(model, tok, scaler, items, dev, is_discrete=is_disc)

    mol_items = []
    meta_by_mid = {}
    for idx, item in enumerate(items):
        sps = item["sps"]
        single_items = []
        for sp in sps[:4]:
            it_s = prep_single_spec(sp, scaler)
            if it_s is not None and it_s[3] >= 3:
                single_items.append(it_s[:4])
        if not single_items:
            continue
        mer_item = build_merged_spec_item(sps[:6], scaler)
        anchor_it = mer_item[:4] if (mer_item is not None and mer_item[3] >= 3) else single_items[0]
        mid = f"m_{idx}"
        mol_items.append({"mid": mid, "anchor_it": anchor_it, "single_items": single_items})
        meta_by_mid[mid] = item

    raw_by_mid = generate_batched_for_backbone(
        model=model,
        tok=tok,
        kind=kind,
        mol_items=mol_items,
        pack_spec_tensors_fn=pack_spec_tensors,
        device=dev,
        amp_ok=(dev.type == "cuda"),
        n_mer=n_mer,
        n_cons=n_cons,
        th_temp=th_temp,
        batch_mols=batch_mols,
    )

    tot_raw = tot_valid = tot_mass_ok = 0
    raw_hit = rep_hit = form_hit = tan50 = tan70 = 0
    tan_sum = 0.0
    solved_raw, solved_rep = [], []

    for x in mol_items:
        mid = x["mid"]
        item = meta_by_mid[mid]
        tmass = float(item["target_mass"])
        tol_da = max(0.004, tmass * 12.0 * 1e-6)
        tk = str(item["tkey"])[:14]
        gsmi = str(item.get("gt_smi") or "")
        gm = Chem.MolFromSmiles(gsmi) if gsmi else None
        gfp = MFPGEN.GetFingerprint(gm) if gm is not None else None
        gfm = rdMolDescriptors.CalcMolFormula(gm) if gm is not None else ""

        raw_smis = raw_by_mid.get(mid) or []
        tot_raw += len(raw_smis)
        exact_iks, rep_iks, fms = set(), set(), set()
        rc = Counter()
        for rs in raw_smis:
            p = _canon_ik14_mass(rs)
            if p is None:
                continue
            tot_valid += 1
            csmi, ik, mm_v = p
            rc[csmi] += 1
            if abs(mm_v - tmass) <= tol_da:
                tot_mass_ok += 1
                exact_iks.add(ik)
                rep_iks.add(ik)
                mc_m = Chem.MolFromSmiles(csmi)
                if mc_m is not None:
                    fms.add(rdMolDescriptors.CalcMolFormula(mc_m))
        for csmi, _ in rc.most_common(16):
            mc_m = Chem.MolFromSmiles(csmi)
            if mc_m is None:
                continue
            mm_v = float(rdMolDescriptors.CalcExactMolWt(mc_m))
            if tol_da < abs(tmass - mm_v) <= 60.0:
                for rik, rsmi in repair_one_edit_exact_mass(csmi, tmass, tol_da, max_out=8).items():
                    rep_iks.add(rik)
                    mr = Chem.MolFromSmiles(rsmi)
                    if mr is not None:
                        fms.add(rdMolDescriptors.CalcMolFormula(mr))
        if tk in exact_iks:
            raw_hit += 1
            solved_raw.append(tk)
        if tk in rep_iks:
            rep_hit += 1
            solved_rep.append(tk)
        if gfm and gfm in fms:
            form_hit += 1
        best_t = 0.0
        if gfp is not None:
            for csmi in list(rc.keys())[:24]:
                mc_m = Chem.MolFromSmiles(csmi)
                if mc_m is not None:
                    best_t = max(best_t, float(DataStructs.TanimotoSimilarity(MFPGEN.GetFingerprint(mc_m), gfp)))
        tan_sum += best_t
        if best_t >= 0.50:
            tan50 += 1
        if best_t >= 0.70:
            tan70 += 1

    n = max(1, len(mol_items))
    return {
        "n": n, "tf_nll": round(nll, 4),
        "raw_hit": raw_hit, "raw_pct": round(100.0 * raw_hit / n, 2),
        "rep_hit": rep_hit, "rep_pct": round(100.0 * rep_hit / n, 2),
        "form_pct": round(100.0 * form_hit / n, 2),
        "tan50_pct": round(100.0 * tan50 / n, 2),
        "tan70_pct": round(100.0 * tan70 / n, 2),
        "mean_tan": round(tan_sum / n, 4),
        "valid_pct": round(100.0 * tot_valid / max(1, tot_raw), 1),
        "mass_ok_pct": round(100.0 * tot_mass_ok / max(1, tot_valid), 1),
        "solved_raw_ids": solved_raw, "solved_rep_ids": solved_rep,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--eval_bundle", default="/content/b8_v4_data/eval_bundle.pt")
    ap.add_argument("--out_json", default="/content/results/v153_shootout_24samp.json")
    ap.add_argument("--n_cons", type=int, default=12)
    ap.add_argument("--n_mer", type=int, default=12)
    ap.add_argument("--batch_mols", type=int, default=12)
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[SHOOTOUT-BATCH] Device={dev} | n_cons={args.n_cons} n_mer={args.n_mer} batch_mols={args.batch_mols}", flush=True)
    eval_bundle = torch.load(args.eval_bundle, map_location="cpu", weights_only=False)
    manifest = json.loads(Path(args.manifest).read_text())

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []
    if out_path.is_file():
        try:
            prev = json.loads(out_path.read_text())
            results = list(prev.get("models") or [])
        except Exception:
            results = []
    done_names = {r["name"] for r in results}

    for entry in manifest:
        nm = entry["name"]
        ckp = Path(entry["path"])
        if nm in done_names:
            print(f"[SHOOTOUT] Skipping already-evaluated {nm}", flush=True)
            continue
        if not ckp.is_file():
            print(f"[SHOOTOUT] WARN missing {ckp}, skipping {nm}", flush=True)
            continue

        t0 = time.time()
        th_steps = entry.get("eval_think_steps")
        model, tok, scaler, ck, kind = load_any_b8_v153_checkpoint(ckp, dev, eval_think_steps=th_steps)
        th_temp = float(entry["th_temp"]) if (kind == "discrete" and entry.get("th_temp")) else (0.90 if kind == "discrete" else None)

        u = eval_cohort_batched(model, tok, scaler, kind, eval_bundle["unseen159"][:156], dev, args.n_cons, args.n_mer, args.batch_mols, th_temp)
        d = eval_cohort_batched(model, tok, scaler, kind, eval_bundle["dm200_fails"][:58], dev, args.n_cons, args.n_mer, args.batch_mols, th_temp)
        comp = round(
            0.45 * (u["rep_pct"] / 100.0)
            + 0.45 * (d["rep_pct"] / 100.0)
            + 0.15 * d["mean_tan"]
            + 0.10 * (d["tan70_pct"] / 100.0)
            + 0.10 * (d["form_pct"] / 100.0)
            - 0.05 * u["tf_nll"],
            4,
        )
        sec = round(time.time() - t0, 1)
        print(
            f"[S24 {nm:26s} | {kind:12s}] CV={comp:.4f} | "
            f"U156: nll={u['tf_nll']:.3f} raw={u['raw_hit']:2d} rep={u['rep_hit']:2d}({u['rep_pct']:4.1f}%) tan={u['mean_tan']:.3f} | "
            f"DM58: nll={d['tf_nll']:.3f} raw={d['raw_hit']:2d} rep={d['rep_hit']:2d}({d['rep_pct']:4.1f}%) frm={d['form_pct']:4.1f}% tan={d['mean_tan']:.3f} [{sec}s]",
            flush=True,
        )
        rec = {
            "name": nm,
            "filename": ckp.name,
            "path": str(ckp),
            "era": entry.get("era", "part2"),
            "arch": kind,
            "spikes": int(entry.get("spikes", 0)),
            "gn95": float(entry.get("gn95", 0.0)),
            "th_temp": th_temp,
            "eval_think_steps": int(getattr(model, "eval_think_steps", 6)) if kind in ("latent", "latent_v2") else None,
            "composite_cv": comp,
            "unseen156": u,
            "dm58": d,
            "seconds": sec,
        }
        results.append(rec)
        done_names.add(nm)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        out_path.write_text(json.dumps({"models": results}, indent=2) + "\n", encoding="utf-8")

    # =========================================================================
    # Leaderboard + Exact Combinatorial C(N, 5) Optimal Roster Selection
    # =========================================================================
    results.sort(key=lambda r: -r["composite_cv"])
    print("\n=== UNIFIED 24-SAMPLE (12+12) HEAD-TO-HEAD SHOOTOUT LEADERBOARD ===", flush=True)
    hdr = f"{'MODEL':28s} {'ERA':6s} {'ARCH':12s} {'CV24':7s} | {'U_NLL':6s} {'U_RAW':5s} {'U_REP':5s} {'U_TAN':6s} | {'D_NLL':6s} {'D_RAW':5s} {'D_REP':5s} {'D_FRM':5s} {'D_TAN':6s} | {'SPK':3s}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        u, d = r["unseen156"], r["dm58"]
        print(
            f"{r['name']:28s} {r['era']:6s} {r['arch']:12s} {r['composite_cv']:7.4f} | "
            f"{u['tf_nll']:6.3f} {u['raw_hit']:5d} {u['rep_hit']:5d} {u['mean_tan']:6.3f} | "
            f"{d['tf_nll']:6.3f} {d['raw_hit']:5d} {d['rep_hit']:5d} {d['form_pct']:5.1f} {d['mean_tan']:6.3f} | "
            f"{r['spikes']:3d}"
        )

    pool = [r for r in results if r["era"] != "base"]
    if len(pool) < 5:
        pool = results

    best_combos = []
    for comb in itertools.combinations(range(len(pool)), min(5, len(pool))):
        sub = [pool[i] for i in comb]
        u_cnt = Counter()
        d_cnt = Counter()
        for r in sub:
            for ik in r["unseen156"]["solved_rep_ids"]:
                u_cnt[ik] += 1
            for ik in r["dm58"]["solved_rep_ids"]:
                d_cnt[ik] += 1
        u_uni = len(u_cnt)
        d_uni = len(d_cnt)
        u_2bb = sum(1 for v in u_cnt.values() if v >= 2)
        d_2bb = sum(1 for v in d_cnt.values() if v >= 2)
        n_arch = len({r["arch"] for r in sub})
        n_part2 = sum(1 for r in sub if r["era"] == "part2")
        mean_cv = float(np.mean([r["composite_cv"] for r in sub]))
        max_spk = max(r["spikes"] for r in sub)
        smooth_pen = 0.40 if max_spk > 10 else 0.0
        score = (
            2.20 * d_uni
            + 1.00 * u_uni
            + 0.45 * d_2bb
            + 0.15 * u_2bb
            + 12.0 * mean_cv
            + 0.60 * n_arch
            - smooth_pen
        )
        best_combos.append({
            "score": round(score, 4),
            "names": [r["name"] for r in sub],
            "archs": [r["arch"] for r in sub],
            "eras": [r["era"] for r in sub],
            "dm58_union": d_uni,
            "dm58_2bb": d_2bb,
            "unseen_union": u_uni,
            "unseen_2bb": u_2bb,
            "mean_cv": round(mean_cv, 4),
            "n_arch": n_arch,
            "n_part2": n_part2,
            "max_spikes": max_spk,
        })
    best_combos.sort(key=lambda c: -c["score"])

    print("\n=== TOP 10 EXACT OPTIMAL 5-BACKBONE SUBSETS (24-SAMPLE APPLES-TO-APPLES) ===", flush=True)
    for i, c in enumerate(best_combos[:10], 1):
        print(
            f"  #{i:2d} score={c['score']:.2f} | DM58={c['dm58_union']}/58 ({100*c['dm58_union']/58:.1f}%, >=2bb={c['dm58_2bb']}) "
            f"| UNSEEN={c['unseen_union']}/156 ({100*c['unseen_union']/156:.1f}%, >=2bb={c['unseen_2bb']}) "
            f"| meanCV={c['mean_cv']:.4f} | archs={c['n_arch']} | {c['names']}",
            flush=True,
        )

    zero_spk = [c for c in best_combos if c["max_spikes"] == 0]
    if zero_spk:
        z0 = zero_spk[0]
        print(
            f"\n  [BEST ZERO-SPIKE 5-BB] score={z0['score']:.2f} | DM58={z0['dm58_union']}/58 (>=2bb={z0['dm58_2bb']}) "
            f"| UNSEEN={z0['unseen_union']}/156 (>=2bb={z0['unseen_2bb']}) | meanCV={z0['mean_cv']:.4f} | {z0['names']}",
            flush=True,
        )

    def _era_stats(sub_models: List[Dict[str, Any]], tag: str) -> Dict[str, Any]:
        u_s = set().union(*(set(r["unseen156"]["solved_rep_ids"]) for r in sub_models)) if sub_models else set()
        d_s = set().union(*(set(r["dm58"]["solved_rep_ids"]) for r in sub_models)) if sub_models else set()
        print(f"  [ERA {tag:24s}] n={len(sub_models)} | UNSEEN={len(u_s)}/156 ({100*len(u_s)/156:.1f}%) | DM58={len(d_s)}/58 ({100*len(d_s)/58:.1f}%)")
        return {"tag": tag, "n": len(sub_models), "unseen_union": len(u_s), "dm58_union": len(d_s), "names": [r["name"] for r in sub_models]}

    print("\n=== ERA-BY-ERA 24-SAMPLE COMPARISON ===", flush=True)
    era_summary = [
        _era_stats([r for r in results if r["era"] == "base"], "Pre-Jq Base (v3)"),
        _era_stats([r for r in results if r["era"] == "p12"], "Old Phase-1/2 Champions"),
        _era_stats([r for r in results if r["era"] == "part2"], "All Part-2 Finalists"),
    ]
    if best_combos:
        win_set = [r for r in pool if r["name"] in best_combos[0]["names"]]
        era_summary.append(_era_stats(win_set, "Optimal Top-5 Roster"))

    out_path.write_text(
        json.dumps(
            {
                "n_cons": args.n_cons,
                "n_mer": args.n_mer,
                "batch_mols": args.batch_mols,
                "models": results,
                "top10_subsets": best_combos[:10],
                "best_zero_spike_subset": zero_spk[0] if zero_spk else None,
                "era_summary": era_summary,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"\n[SHOOTOUT-BATCH] DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
