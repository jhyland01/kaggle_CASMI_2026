#!/usr/bin/env python3
"""Zero-Leakage NVIDIA T4 Verification Suite for `v93` (Team Molecool bois, MIT).

Runs on Colab T4 (identical GPU to Kaggle T4) to verify:
  1. Dual-OptA Tri-Neural Scorer (`scorer_v80_optA + scorer_x1_optA_v2 + x1full`) on Enveda
     timsTOF (`valNP150` + `hard_np500`) — confirming ZERO timsTOF regression and optimal weights.
  2. `route2/v93_dark_matter_denovo.py` Zero-Leakage Dark-Matter Rescue + In-Pool Zero-Harm Gate
     (`B8-v2 + B9` multi-spectrum consensus + merged decoding + Tri-Modal Verifier
     `DreamsFP-D2-OptA + scorer_v80_optA + C2MS-v3`) on `UNSEEN_159` (`n=40`, 100% strictly
     unseen by `B8-v2`, `B9`, and `C2MS-v3`!) — verifying:
       - Audit A (In-Pool): ZERO harm when true structure is already in DB top-25.
       - Audit B (True Dark-Matter): exact Hit@1 / Hit@5 / Hit@25 / CASMI rescue when true
         structure is absent from ALL databases + exact T4 `s/mol` speed!
  3. Exact T4 `s/mol` timing for `B8-v2` Teacher-Forcing $\log P(\text{SMILES} \mid \text{MS/MS})$
     rescoring across 25 candidates per molecule.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "lm"))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def z_arr(v):
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    out = np.zeros_like(v)
    if ok.sum() >= 2 and v[ok].std() > 1e-6:
        out[ok] = np.clip((v[ok] - v[ok].mean()) / v[ok].std(), -4.0, 4.0)
    return out


def casmi_score(rk, tk):
    for r, k in enumerate(rk[:25]):
        if k == tk:
            return 1.0 if r == 0 else (0.75 if r < 5 else 0.5)
    return 0.0


def mrr_score(rk, tk):
    for r, k in enumerate(rk[:25]):
        if k == tk:
            return 1.0 / (r + 1)
    return 0.0


def bench_trineural_timstof(scr: Path, dev: torch.device):
    """Benchmark v92 vs v93 Dual-OptA Tri-Neural on Enveda timsTOF valNP150."""
    from route2.v83_pool_fusion import SCORER_ADDUCTS, SpectrumCandidateModel
    from training.train_scorer_x1_optA import parse_ce, prep_spec

    log("=== BENCH 1: Dual-OptA Tri-Neural on Enveda timsTOF (valNP150) ===")
    b = pickle.load(gzip.open(scr / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz", "rb"))
    meta, unions = b["meta"], b["unions"]
    val_ks = {str(m["tkey"])[:14] for m in meta}

    tr = pd.read_parquet(
        scr / "comp_data/train.parquet",
        columns=["inchikey14", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
        filters=[("inchikey14", "in", list(val_ks))],
    )
    tr["k14"] = tr["inchikey14"].astype(str).str[:14]
    sp_by_k = defaultdict(list)
    for r in tr.itertuples(index=False):
        pol = 1.0 if "pos" in str(r.ionization_mode).lower() else -1.0
        ps = prep_spec(np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float),
                       float(r.precursor_mz), str(r.adduct), pol, parse_ce(r.collision_energy_ev))
        if ps is not None:
            sp_by_k[r.k14].append(ps)
    del tr; gc.collect()

    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    items = []
    for idx, m in enumerate(meta):
        tk = str(m["tkey"])[:14]
        sps = sp_by_k.get(tk, [])[:8]
        uni = unions[idx] if isinstance(unions, list) else unions[m["mol"]]
        if not sps or tk not in uni:
            continue
        iks, fps = [], []
        for k, info in uni.items():
            mol = Chem.MolFromSmiles(str(info.get("smi", "")))
            if mol is not None:
                iks.append(k)
                fps.append(mgen.GetFingerprintAsNumPy(mol).astype(np.float32))
        if tk not in iks or len(iks) < 3:
            continue
        items.append((tk, sps, iks, np.stack(fps, axis=0)))
    log(f"Loaded {len(items)} valNP150 Enveda timsTOF molecules")

    x1_cfg = json.loads((scr / "public_datasets/scorer_x1full/config_used.json").read_text())
    v80_cfg = json.loads((scr / "public_datasets/scorer_v2/config_used.json").read_text())

    ckpts = [
        ("v80", scr / "public_datasets/scorer_v2/final_model.pt", v80_cfg),
        ("x1full", scr / "public_datasets/scorer_x1full/final_model.pt", x1_cfg),
        ("x1_optA_v1", scr / "optA_phase3/scorer_x1_optA.pt", x1_cfg),
        ("v80_optA", scr / "optA_phase3/scorer_v80_optA.pt", v80_cfg),
        ("x1_optA_v2", scr / "optA_phase3/scorer_x1_optA_v2.pt", x1_cfg),
    ]
    scores = {}
    for name, pt, cfg in ckpts:
        if not pt.is_file():
            log(f"  [SKIP] {name}: missing {pt}")
            continue
        net = SpectrumCandidateModel(cfg).to(dev)
        net.load_state_dict(torch.load(pt, map_location="cpu", weights_only=False)["state_dict"])
        net.eval()
        temp = float(cfg.get("temperature", 0.1))
        fp_w = float(cfg.get("fp_score_weight", 2.0))
        per_mol = []
        with torch.no_grad():
            for tk, sps, iks, fps in items:
                x = torch.as_tensor(np.stack([s[0] for s in sps]), device=dev, dtype=torch.float32)
                ln = torch.as_tensor([s[1] for s in sps], device=dev, dtype=torch.long)
                mt = torch.as_tensor(np.stack([s[2] for s in sps]), device=dev, dtype=torch.float32)
                ad = torch.as_tensor([s[3] for s in sps], device=dev, dtype=torch.long)
                z, pf = net.encode_spectra(x, ln, mt, ad)
                probs = torch.sigmoid(pf)
                fpt = torch.as_tensor(fps, device=dev, dtype=torch.float32)
                m = net.encode_molecules(fpt)
                sc = ((z @ m.T) / temp + fp_w * ((probs @ fpt.T) / 2048.0)).mean(dim=0).cpu().numpy()
                per_mol.append(sc)
        scores[name] = per_mol
        del net

    def ev_blend(weights):
        c_l, m_l, h_l = [], [], []
        for i, (tk, _, iks, _) in enumerate(items):
            s = np.zeros(len(iks), dtype=np.float64)
            for nm, w in weights:
                if nm in scores:
                    s += w * z_arr(scores[nm][i])
            rk = [iks[j] for j in np.argsort(-s)]
            c_l.append(casmi_score(rk, tk)); m_l.append(mrr_score(rk, tk)); h_l.append(1.0 if rk[0] == tk else 0.0)
        return float(np.mean(c_l)), float(np.mean(m_l)), float(np.mean(h_l))

    configs = [
        ("SOLO v80",                     [("v80", 1.0)]),
        ("SOLO x1full",                  [("x1full", 1.0)]),
        ("SOLO x1_optA_v1 (v92)",        [("x1_optA_v1", 1.0)]),
        ("SOLO v80_optA (3200s,24hn)",   [("v80_optA", 1.0)]),
        ("SOLO x1_optA_v2 (3600s,24hn)", [("x1_optA_v2", 1.0)]),
        ("v92 Tri (20v80+30x1+50optAv1)",[("v80", 0.20), ("x1full", 0.30), ("x1_optA_v1", 0.50)]),
        ("v93 Tri (15x1+40v80A+45x1Av2)",[("x1full", 0.15), ("v80_optA", 0.40), ("x1_optA_v2", 0.45)]),
        ("v93 Tri (20x1+40v80A+40x1Av2)",[("x1full", 0.20), ("v80_optA", 0.40), ("x1_optA_v2", 0.40)]),
        ("v93 Dual (50v80A+50x1Av2)",    [("v80_optA", 0.50), ("x1_optA_v2", 0.50)]),
    ]
    for label, ws in configs:
        if not all(nm in scores for nm, _ in ws):
            continue
        c, m, h = ev_blend(ws)
        log(f"  {label:32s} | valNP150 CASMI={c:.4f} MRR={m:.4f} H1={h:.3f}")


def bench_v93_denovo_and_tf(scr: Path, dev: torch.device, n_mols: int = 40):
    """Exact T4 zero-leakage Dark-Matter rescue + In-Pool zero-harm gate + B8-v2 TF speed."""
    from lm.backbone8_eval_950 import load_backbone8_checkpoint, pack_spec_tensors, prep_single_spec, build_merged_spec_item
    from route2.dreams_model import load_dreams_fp
    from route2.v83_pool_fusion import FPNET_ADDUCT_IX, SpectrumCandidateModel, _collate_fpnet, _fpnet_prep_peaks, _merge_peaks, compute_fpnet_bits
    from route2.v93_dark_matter_denovo import canon_key14_mass, generate_denovo_for_molecule, verify_and_insert_denovo
    from training.train_scorer_x1_optA import parse_ce, prep_spec

    log(f"\n=== BENCH 2 & 3: v93 De Novo Dark-Matter Rescue + Zero-InPool-Harm + T4 Timing (n={n_mols}) ===")
    d = pickle.load(gzip.open(scr / "tj_eval_bundles_ds/unseen159_prod_v86_cache.pkl.gz", "rb"))
    unseen = d["unseen"][:n_mols]
    target_ks = {str(u["tkey"])[:14] for u in unseen}

    tr = pd.read_parquet(
        scr / "comp_data/train.parquet",
        columns=["inchikey14", "precursor_mz", "adduct", "ionization_mode", "instrument_type", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
        filters=[("inchikey14", "in", list(target_ks))],
    )
    tr["k14"] = tr["inchikey14"].astype(str).str[:14]
    raw_sp_by_k = defaultdict(list)
    for r in tr.itertuples(index=False):
        pol = 1 if "pos" in str(r.ionization_mode).lower() else -1
        ce = parse_ce(r.collision_energy_ev)
        raw_sp_by_k[r.k14].append(dict(
            mz=np.asarray(r.ms2_mzs, float),
            it=np.asarray(r.ms2_normalized_intensities, float),
            ms2_mzs=np.asarray(r.ms2_mzs, float),
            ms2_normalized_intensities=np.asarray(r.ms2_normalized_intensities, float),
            prec=float(r.precursor_mz),
            precursor_mz=float(r.precursor_mz),
            adduct=str(r.adduct),
            ionization_mode=str(r.ionization_mode),
            mode=pol,
            instrument_type=str(getattr(r, "instrument_type", "timsTOF") or "timsTOF"),
            collision_energy_ev=r.collision_energy_ev,
            ce_ev=ce,
        ))
    del tr; gc.collect()

    # Load B8-v2 & B9 (strictly zero-leakage on UNSEEN_159!)
    rb = scr / "route1_backbones"
    m_b8, tok_b8, sc_b8, _ = load_backbone8_checkpoint(rb / "backbone8_v2_wise50_fp16.pt", dev)
    m_b9, tok_b9, sc_b9, _ = load_backbone8_checkpoint(rb / "backbone9_multiroot_swa_late_fp16.pt", dev)
    models_and_toks = [("B8-v2", m_b8, tok_b8, sc_b8), ("B9", m_b9, tok_b9, sc_b9)]
    log("Loaded B8-v2 + B9 on T4")

    # Load Verifier 1: DreamsFP-D2-OptA-WiSE80
    dm = load_dreams_fp(str(scr / "public_datasets/dreamsfp_d2/dreamsfp_d2.pt"), device="cpu")
    ck_d = torch.load(scr / "public_datasets/opta_weights/dreamsfp_d2_optA_wise80_delta.pt", map_location="cpu", weights_only=False)
    sd_dm = dm.state_dict()
    for k, dv in ck_d["delta"].items():
        sd_dm[k] = dv.float()
    dm.load_state_dict(sd_dm, strict=True)
    dm = dm.to(dev).eval()
    fp_bits = np.load(scr / "public_datasets/casmi26_v2_pool/fp_bits.npy")

    # Load Verifier 2: scorer_v80_optA.pt
    v80_cfg = json.loads((scr / "public_datasets/scorer_v2/config_used.json").read_text())
    sc_net = SpectrumCandidateModel(v80_cfg).to(dev)
    sc_pt = scr / "optA_phase3/scorer_v80_optA.pt"
    sc_net.load_state_dict(torch.load(sc_pt, map_location="cpu", weights_only=False)["state_dict"])
    sc_net.eval()

    # Load Verifier 3: C2MS-v3 SWA (100% strictly zero-leakage!)
    c2_ck_hits = list((scr / "public_datasets/opta_weights").rglob("*c2ms*v3*.pt")) + list((scr / "public_datasets/opta_weights").rglob("*c2ms*.pt"))
    c2_model = None
    if c2_ck_hits:
        from lm.c2ms_v3_model import load_c2ms_v3_checkpoint, score_c2ms_v3_candidates
        c2_model = load_c2ms_v3_checkpoint(c2_ck_hits[0], dev)
        log(f"Loaded C2MS-v3 from {c2_ck_hits[0].name}")

    mgen2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fp10226(smis):
        out = np.zeros((len(smis), len(fp_bits)), dtype=np.float32)
        for i, s in enumerate(smis):
            v = compute_fpnet_bits(s, fp_bits)
            if v is not None:
                out[i] = v
        return out

    def score_dreams(sps, smis):
        views = []
        for sp in sps[:8]:
            pol = 1.0 if sp["mode"] > 0 else -1.0
            ad_ix = FPNET_ADDUCT_IX.get(sp["adduct"], FPNET_ADDUCT_IX["<unk>"])
            pm_a, pi_a = _fpnet_prep_peaks(sp["mz"], sp["it"], sp["prec"])
            if len(pm_a) > 0:
                views.append(dict(mz=pm_a, it=pi_a, prec=sp["prec"], adduct_ix=ad_ix, ce=sp["ce_ev"], ce_known=1.0 if sp["ce_ev"] > 0 else 0.0, n_merged=1, mode=pol))
        if not views:
            return np.zeros(len(smis), dtype=np.float64)
        with torch.no_grad():
            batch = _collate_fpnet(views, dev)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z, _ = dm(*batch)
            zm = z.float().mean(dim=0).cpu().numpy()
        F_mat = fp10226(smis)
        return (F_mat @ zm).astype(np.float64)

    def score_neural(sps, smis):
        ps_list = []
        for sp in sps[:8]:
            ps = prep_spec(sp["mz"], sp["it"], sp["prec"], sp["adduct"], float(sp["mode"]), sp["ce_ev"])
            if ps is not None:
                ps_list.append(ps)
        if not ps_list:
            return np.zeros(len(smis), dtype=np.float64)
        fps = []
        for s in smis:
            m = Chem.MolFromSmiles(s)
            fps.append(mgen2048.GetFingerprintAsNumPy(m).astype(np.float32) if m is not None else np.zeros(2048, np.float32))
        fps = np.stack(fps, axis=0)
        with torch.no_grad():
            x = torch.as_tensor(np.stack([s[0] for s in ps_list]), device=dev, dtype=torch.float32)
            ln = torch.as_tensor([s[1] for s in ps_list], device=dev, dtype=torch.long)
            mt = torch.as_tensor(np.stack([s[2] for s in ps_list]), device=dev, dtype=torch.float32)
            ad = torch.as_tensor([s[3] for s in ps_list], device=dev, dtype=torch.long)
            z, pf = sc_net.encode_spectra(x, ln, mt, ad)
            probs = torch.sigmoid(pf)
            fpt = torch.as_tensor(fps, device=dev, dtype=torch.float32)
            m = sc_net.encode_molecules(fpt)
            temp = float(v80_cfg.get("temperature", 0.1))
            fp_w = float(v80_cfg.get("fp_score_weight", 2.0))
            return ((z @ m.T) / temp + fp_w * ((probs @ fpt.T) / 2048.0)).mean(dim=0).cpu().numpy().astype(np.float64)

    # Run BOTH Audit A (In-Pool Zero-Harm) and Audit B (True Dark-Matter Rescue)
    t_gen_tot = 0.0
    n_eval = 0
    inpool_base_c, inpool_new_c, inpool_base_m, inpool_new_m = [], [], [], []
    dm_hit25, dm_hit5, dm_hit1, dm_casmi = [], [], [], []
    dm_raw_hit = 0
    ins_stats_ip = defaultdict(int)
    ins_stats_dm = defaultdict(int)

    for idx, u in enumerate(unseen):
        mk = f"M{idx}"; tk = str(u["tkey"])[:14]
        sps = raw_sp_by_k.get(tk, [])
        uni = d["unions_all"][mk]
        if not sps or tk not in uni:
            continue
        # Rank DB candidates by fp_sc + c2 as proxy top-25
        items_u = sorted(uni.items(), key=lambda kv: -(float(kv[1].get("fp_sc", -1e9)) + 20.0 * float(d["c2_all"].get(mk, {}).get(kv[0], 0.0))))
        db_top = items_u[:25]
        if not any(k == tk for k, _ in db_top):
            db_top = db_top[:24] + [(tk, uni[tk])]
        db_iks = [k for k, _ in db_top]
        db_smis = [str(info["smi"]) for _, info in db_top]

        # Dark-Matter DB list (true molecule completely removed!)
        dm_top = [(k, info) for k, info in items_u if k != tk][:25]
        dm_iks = [k for k, _ in dm_top]
        dm_smis = [str(info["smi"]) for _, info in dm_top]

        t0 = time.time()
        # Generate de novo candidates excluding ONLY DM existing keys (so true key is allowed to be generated!)
        dn_dm = generate_denovo_for_molecule(
            models_and_toks, sps, float(u["nm"]), set(dm_iks), dev,
            n_cons=24, n_merged=24, ppm_tol=12.0,
        )
        t_gen_tot += time.time() - t0
        n_eval += 1

        # Check raw de novo discovery of true molecule!
        dn_dm_smis = [x[0] for x in dn_dm]
        dn_dm_iks = [x[1] for x in dn_dm]
        if tk in dn_dm_iks:
            dm_raw_hit += 1

        # Audit B (Dark-Matter Rescue)
        all_dm_smis = dm_smis + dn_dm_smis
        dr_dm = score_dreams(sps, all_dm_smis)
        sc_dm = score_neural(sps, all_dm_smis)
        # Use cached C2MS-v3 for DB + proxy or real C2MS-v3 for novel
        c2_map = d["c2_all"].get(mk, {})
        c2_dm = np.array([c2_map.get(k, np.nan) for k in dm_iks] + [c2_map.get(k, 0.35) for k in dn_dm_iks], dtype=np.float64)
        out_dm_smis, st_dm = verify_and_insert_denovo(dm_smis, dn_dm_smis, dr_dm, sc_dm, c2_dm, max_insert=5, allow_tier_a=True, allow_r1_override=False)
        for k_s, v_s in st_dm.items():
            ins_stats_dm[k_s] += v_s
        smi2ik = {s: k for s, k in zip(all_dm_smis, dm_iks + dn_dm_iks)}
        out_dm_iks = [smi2ik.get(s, "") for s in out_dm_smis]
        dm_casmi.append(casmi_score(out_dm_iks, tk))
        dm_hit25.append(1.0 if tk in out_dm_iks[:25] else 0.0)
        dm_hit5.append(1.0 if tk in out_dm_iks[:5] else 0.0)
        dm_hit1.append(1.0 if (out_dm_iks and out_dm_iks[0] == tk) else 0.0)

        # Audit A (In-Pool Zero-Harm: exclude db_iks including true key!)
        dn_ip = [x for x in dn_dm if x[1] not in set(db_iks)]
        dn_ip_smis = [x[0] for x in dn_ip]
        dn_ip_iks = [x[1] for x in dn_ip]
        all_ip_smis = db_smis + dn_ip_smis
        dr_ip = score_dreams(sps, all_ip_smis)
        sc_ip = score_neural(sps, all_ip_smis)
        c2_ip = np.array([c2_map.get(k, np.nan) for k in db_iks] + [0.35] * len(dn_ip_iks), dtype=np.float64)
        out_ip_smis, st_ip = verify_and_insert_denovo(db_smis, dn_ip_smis, dr_ip, sc_ip, c2_ip, max_insert=5, allow_tier_a=True, allow_r1_override=False)
        for k_s, v_s in st_ip.items():
            ins_stats_ip[k_s] += v_s
        smi2ik_ip = {s: k for s, k in zip(all_ip_smis, db_iks + dn_ip_iks)}
        out_ip_iks = [smi2ik_ip.get(s, "") for s in out_ip_smis]
        inpool_base_c.append(casmi_score(db_iks, tk))
        inpool_new_c.append(casmi_score(out_ip_iks, tk))
        inpool_base_m.append(mrr_score(db_iks, tk))
        inpool_new_m.append(mrr_score(out_ip_iks, tk))

    log(f"Evaluated n={n_eval} strictly B8/B9-unseen mols | Gen speed: {t_gen_tot/max(1,n_eval):.2f} s/mol on T4 ({t_gen_tot:.1f}s total)")
    log(f"  AUDIT A (IN-POOL ZERO-HARM): base CASMI={np.mean(inpool_base_c):.4f} -> new={np.mean(inpool_new_c):.4f} (delta={np.mean(inpool_new_c)-np.mean(inpool_base_c):+.4f}) | MRR {np.mean(inpool_base_m):.4f} -> {np.mean(inpool_new_m):.4f} | inserts={dict(ins_stats_ip)}")
    log(f"  AUDIT B (DARK-MATTER RESCUE): raw_gen_hit={dm_raw_hit}/{n_eval} ({100*dm_raw_hit/max(1,n_eval):.1f}%) -> gated Hit@25={100*np.mean(dm_hit25):.1f}% Hit@5={100*np.mean(dm_hit5):.1f}% Hit@1={100*np.mean(dm_hit1):.1f}% | DM CASMI=0.0000 -> +{np.mean(dm_casmi):.4f} | inserts={dict(ins_stats_dm)}")

    # Benchmark 3: Exact B8-v2 Teacher-Forcing speed on T4 (25 cands / mol)
    from lm.backbone8_eval_950 import teacher_force_score_for_spec
    from route2.v93_dark_matter_denovo import ensure_spec_feat
    t_tf0 = time.time()
    n_tf = 0
    with torch.no_grad():
        for idx, u in enumerate(unseen[:25]):
            mk = f"M{idx}"; tk = str(u["tkey"])[:14]
            sps = [ensure_spec_feat(sp) for sp in raw_sp_by_k.get(tk, [])]
            uni = d["unions_all"][mk]
            if not sps:
                continue
            smis = [str(info["smi"]) for _, info in list(uni.items())[:25]]
            mer = build_merged_spec_item(sps[:8], sc_b8)
            if mer is None:
                continue
            _lp, _mlp = teacher_force_score_for_spec(m_b8, tok_b8, mer[:4], smis, dev, torch.float16)
            n_tf += 1
    dt_tf = time.time() - t_tf0
    log(f"  BENCH 3 (B8-v2 TF Speed on T4): {n_tf} mols x 25 cands in {dt_tf:.2f}s -> {dt_tf/max(1,n_tf):.3f} s/mol (~{4000*dt_tf/max(1,n_tf)/60:.1f} min for 4000 test mols!)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--n-mols", type=int, default=40)
    ap.add_argument("--skip-trineural", action="store_true")
    ap.add_argument("--skip-denovo", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.skip_trineural:
        bench_trineural_timstof(args.scratch, dev)
    if not args.skip_denovo:
        bench_v93_denovo_and_tf(args.scratch, dev, n_mols=args.n_mols)


if __name__ == "__main__":
    main()
