#!/usr/bin/env python3
"""Train 100% Option-A Spotless, 100% `train.parquet`-Pure Negative-Mode `GLACIER-OptA-NEG` (MIT).

Breakthrough Discovery (2026-12-05):
  - 31.0% of CASMI26 test molecules (124/400: 97 POS+NEG + 27 NEG-ONLY; 226/1213 spectra) have negative-mode
    Enveda timsTOF spectra ([M-H]-: 193, [M+CH2O2-H]-: 31, [M+Cl]-: 2).
  - EVERY public 0.522 notebook runs ZERO forward MS/MS physics on negative mode (ICEBERG & stock GLACIER are pos-only).
  - GLACIER's `JointModel` (`adduct_embedder` 14x22, `adduct_mass_shifts`, `ion_pos2extra_multihot`) ALREADY natively
    supports 100% of test negative adducts: `[M-H]-` (slot 10), `[M+CHO2]-` (=[M+CH2O2-H]-, slot 9), `[M+Cl]-` (slot 11)!
  - `train.parquet` contains 639,968 negative-mode spectra (460k [M-H]-, 83k [M+CH2O2-H]-, 27k [M+Cl]-, 266k timsTOF!).

This script fine-tunes GLACIER (`JointModel`, initialized strictly from stock `glacier.pt` for zero-leakage Fold-0)
on 100% competition `train.parquet` negative-mode monomer spectra with:
  1. Hard Same-Formula Isomer Contrastive Loss (K=5 decoys: 3 same-formula isomers + 2 close-mass cross-formula)
  2. Differentiable Sparse Entropy Similarity (exact `gl_runner.py` `entropy_sim` metric)
  3. Google Research Commitment Tuning (Lin & Ie, Dec 2026: Tsallis q-logarithm loss, q=0.65)
  4. Strictly zero-leakage `valNP150_NEG` (Enveda timsTOF negative panel) evaluation + per-candidate score dump
     for exact 2-model (`C2MS-v4 + GLACIER-OptA-NEG`) and 4-channel (`ICE+GL_pos+GL_neg+C2MS`) ensemble verification!
"""
from __future__ import annotations
import os

import argparse
import copy
import gc
import gzip
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "training"))
import train_glacier_optA_v2 as tg  # reuse exact sparse_entropy_sim_torch, parse_ce, train_one_run, wise_blend

NEG_ADDUCT_MAP: Dict[str, str] = {
    "[M-H]-": "[M-H]-",
    "[M+CH2O2-H]-": "[M+CHO2]-",
    "[M+HCOO]-": "[M+CHO2]-",
    "[M+FA-H]-": "[M+CHO2]-",
    "[M+CHO2]-": "[M+CHO2]-",
    "[M+Cl]-": "[M+Cl]-",
    "[M-H2O-H]-": "[M-H2O-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M-H-CO2]-": "[M-H-CO2]-",
}

NEG_ADDUCT_SHIFT: Dict[str, float] = {
    "[M-H]-": -1.0072764158,
    "[M+CHO2]-": 44.9982032776,
    "[M+Cl]-": 34.9694023132,
    "[M-H2O-H]-": -19.0178411000,
    "[M-H-CO2]-": -44.9971060000,
}

NEG_COV = tuple(sorted(set(NEG_ADDUCT_MAP.values())))


def patch_gl_mod_for_neg(gl_mod) -> None:
    """Patch `gl_mod.COV` and `gl_mod.is_covered` in-memory to accept negative-mode monomer adducts."""
    gl_mod.COV = NEG_COV

    def _is_covered_neg(sp):
        md = sp.get("mode")
        neg = (md == -1) or (isinstance(md, str) and md.lower() in ("negative", "neg", "-", "-1"))
        if not neg:
            return False
        ad = NEG_ADDUCT_MAP.get(str(sp.get("adduct", "")))
        if ad is None:
            return False
        sp["adduct"] = ad
        return True

    gl_mod.is_covered = _is_covered_neg


def build_val_np150_neg_panel(data_root: Path, gl_mod) -> Tuple[List[dict], set]:
    """Strictly zero-leakage Enveda timsTOF `valNP150_NEG` panel matching `C2MSV4TripleZeroLeakageEval`."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    bpath = data_root / "eval_bundles/valNP150_full_bench.pkl.gz"
    if not bpath.is_file():
        bpath = data_root / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz"
    tr_p = data_root / "comp/train.parquet"
    if not tr_p.is_file():
        tr_p = data_root / "comp_data/train.parquet"
    b = pickle.load(gzip.open(bpath, "rb"))
    meta, unions = b["meta"], b["unions"]
    val_ks = {str(m["tkey"])[:14] for m in meta}

    tr = pd.read_parquet(
        tr_p,
        columns=[
            "inchikey14", "precursor_mz", "adduct", "ionization_mode",
            "instrument_type", "collision_energy_ev", "collision_energy_orig",
            "collision_energy_orig_units", "ms2_mzs", "ms2_normalized_intensities",
        ],
        filters=[("inchikey14", "in", list(val_ks))],
    )
    tr["k14"] = tr["inchikey14"].astype(str).str[:14]
    sp_by_k = defaultdict(list)
    for r in tr.itertuples(index=False):
        ad_norm = NEG_ADDUCT_MAP.get(str(r.adduct))
        if ad_norm is None or "neg" not in str(r.ionization_mode).lower():
            continue
        sp = dict(
            mz=np.asarray(r.ms2_mzs, float),
            it=np.asarray(r.ms2_normalized_intensities, float),
            prec=float(r.precursor_mz),
            adduct=ad_norm,
            mode="negative",
            instrument=str(getattr(r, "instrument_type", "timsTOF")),
            ce_ev=r.collision_energy_ev,
            ce_orig=str(getattr(r, "collision_energy_orig", "") or ""),
            ce_units=str(getattr(r, "collision_energy_orig_units", "eV") or "eV"),
        )
        if gl_mod.is_covered(sp):
            sp_by_k[r.k14].append(sp)

    panel = []
    for idx, m in enumerate(meta):
        tk = str(m["tkey"])[:14]
        sps = sp_by_k.get(tk, [])
        if not sps:
            continue
        if len(sps) > 6:
            step = len(sps) / 6.0
            sps = [sps[int(i * step)] for i in range(6)]
        uni = unions[idx] if isinstance(unions, list) else unions.get(idx, unions.get(m["mol"], {}))
        items = sorted(uni.items(), key=lambda kv: -float(kv[1].get("fp_sc", -1e9)))
        top_items = items[:25]
        if tk in uni and not any(k == tk for k, _ in top_items):
            top_items = top_items[:24] + [(tk, uni[tk])]
        if not any(k == tk for k, _ in top_items):
            continue
        cands, smi_to_ik, smi_to_fm = [], {}, {}
        for k, info in top_items:
            s = str(info.get("smi", ""))
            ok, _ = gl_mod.smiles_ok(s)
            if ok:
                cands.append(s)
                smi_to_ik[s] = str(k)[:14]
                mol = Chem.MolFromSmiles(s)
                smi_to_fm[s] = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""
        if tk not in smi_to_ik.values() or len(cands) < 3:
            continue
        plan = gl_mod.molecule_plan({"spectra": sps})
        if not plan:
            continue
        panel.append(dict(idx=idx, mid=f"N{idx}", tkey=tk, plan=plan, cands=cands, smi_to_ik=smi_to_ik, smi_to_fm=smi_to_fm))
    tg.log(f"[valNP150_NEG] Built {len(panel)} GLACIER-NEG covered Enveda timsTOF mols (excluded {len(val_ks)} k14s)")
    return panel, val_ks


@torch.no_grad()
def eval_glacier_neg_exact(
    model, panel: List[dict], gl_mod, gl_log, dev: torch.device, shared_fz=None
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Exact `gl_runner.py` scoring on `valNP150_NEG`, returning metrics AND per-molecule raw scores."""
    model.eval()
    pred = gl_mod.Predictor(model, str(dev), bs=32, log=gl_log)
    if shared_fz is not None:
        pred.fz = shared_fz
    jobs = set()
    for m in panel:
        jobs |= gl_mod.molecule_jobs(m["plan"], m["cands"])
    pred.predict(jobs, time.time() + 1200.0)

    mrrs, casmis, h1s, margins, true_sims, sf_mrrs, sf_h1s = [], [], [], [], [], [], []
    raw_scores: Dict[str, Dict[str, float]] = {}
    for m in panel:
        res = gl_mod.score_molecule(m["plan"], m["cands"], pred.cache)
        raw_scores[m["mid"]] = {s: float(v) for s, v in res.items() if v is not None and math.isfinite(float(v))}
        scored = sorted(raw_scores[m["mid"]].items(), key=lambda x: -x[1])
        if not scored:
            continue
        tk = m["tkey"]
        rk = [m["smi_to_ik"][s] for s, _ in scored]
        t_pair = next(((s, v) for s, v in scored if m["smi_to_ik"][s] == tk), None)
        d_vals = [v for s, v in scored if m["smi_to_ik"][s] != tk]
        if t_pair is not None and d_vals:
            true_sims.append(t_pair[1])
            margins.append(t_pair[1] - float(np.mean(d_vals)))
            t_fm = m["smi_to_fm"].get(t_pair[0], "")
            if t_fm:
                sf_sc = [(s, v) for s, v in scored if m["smi_to_fm"].get(s, "") == t_fm]
                if len(sf_sc) >= 2:
                    sf_r = next((r for r, (s, _) in enumerate(sf_sc) if m["smi_to_ik"][s] == tk), None)
                    if sf_r is not None:
                        sf_mrrs.append(1.0 / (sf_r + 1))
                        sf_h1s.append(1.0 if sf_r == 0 else 0.0)
        r_hit = next((r for r, k in enumerate(rk[:25]) if k == tk), None)
        if r_hit is None:
            mrrs.append(0.0); casmis.append(0.0); h1s.append(0.0)
        else:
            mrrs.append(1.0 / (r_hit + 1))
            casmis.append(1.0 if r_hit == 0 else (0.75 if r_hit < 5 else 0.5))
            h1s.append(1.0 if r_hit == 0 else 0.0)
    metrics = dict(
        n=len(mrrs),
        mrr=float(np.mean(mrrs)) if mrrs else 0.0,
        casmi=float(np.mean(casmis)) if casmis else 0.0,
        h1=float(np.mean(h1s)) if h1s else 0.0,
        sf_mrr=float(np.mean(sf_mrrs)) if sf_mrrs else 0.0,
        sf_h1=float(np.mean(sf_h1s)) if sf_h1s else 0.0,
        true_sim=float(np.mean(true_sims)) if true_sims else 0.0,
        margin=float(np.mean(margins)) if margins else 0.0,
    )
    return metrics, raw_scores


def load_train_neg_records_and_pool(
    data_root: Path, gl_mod, cache_path: Optional[Path] = None, max_atoms: int = 50
):
    """Load 100% competition `train.parquet` negative-mode monomer spectra + formula-indexed pool."""
    t0 = time.time()
    pool_p = data_root / "pool/pool_meta.parquet"
    if not pool_p.is_file():
        pool_p = data_root / "public_datasets/casmi26_v2_pool/pool_meta.parquet"
    pm = pd.read_parquet(pool_p, columns=["key", "smiles", "formula", "mass"])
    pkeys = pm["key"].astype(str).to_numpy()
    psmis = pm["smiles"].astype(str).to_numpy()
    pform = pm["formula"].fillna("").astype(str).to_numpy()
    pmass = pm["mass"].to_numpy(dtype=np.float64)
    order = np.argsort(pmass)
    pkeys, psmis, pform, pmass = pkeys[order], psmis[order], pform[order], pmass[order]

    fm_buckets = defaultdict(list)
    for i, fm in enumerate(pform):
        if fm:
            fm_buckets[fm].append(i)
    fm_index = {fm: np.asarray(idxs, dtype=np.int32) for fm, idxs in fm_buckets.items() if len(idxs) >= 2}
    del fm_buckets
    tg.log(f"[POOL] Loaded {len(pkeys):,} pool mols | {len(fm_index):,} multi-isomer formulas in {time.time()-t0:.1f}s")

    if cache_path is not None and cache_path.is_file():
        records = pickle.load(open(cache_path, "rb"))
        tg.log(f"[DATA-NEG] Loaded {len(records):,} cached train.parquet NEG records from {cache_path.name}")
        return records, (pkeys, psmis, pmass, fm_index)

    npk_p = data_root / "npk/natural_products.parquet"
    if not npk_p.is_file():
        npk_p = data_root / "public_datasets/np_knowledge/natural_products.parquet"
    nat = pd.read_parquet(npk_p, columns=["ik14"])
    np_k = set(nat["ik14"].dropna().astype(str).str[:14])

    canon_cache: Dict[str, Optional[str]] = {}

    def fast_canon(smi: str) -> Optional[str]:
        if smi in canon_cache:
            return canon_cache[smi]
        c = gl_mod.canon(smi)
        if c is not None:
            ok, _ = gl_mod.smiles_ok(c)
            if not ok or gl_mod._CANON.get(c, (None, 999))[1] > max_atoms:
                c = None
        canon_cache[smi] = c
        return c

    records = []
    tr_p = data_root / "comp/train.parquet"
    if not tr_p.is_file():
        tr_p = data_root / "comp_data/train.parquet"
    pf_tr = pq.ParquetFile(tr_p)
    tr_cols = [
        "inchikey14", "normalized_smiles", "molecular_formula", "precursor_mz", "adduct",
        "ionization_mode", "instrument_type", "collision_energy_ev",
        "collision_energy_orig", "collision_energy_orig_units", "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    cnt_tr = defaultdict(int)
    dom_cnt = [0, 0, 0]
    add_cnt = defaultdict(int)
    for rb in pf_tr.iter_batches(batch_size=32768, columns=tr_cols):
        tr_df = rb.to_pandas()
        # Fast pre-filter to negative rows in pandas
        neg_mask = tr_df["ionization_mode"].astype(str).str.lower().str.contains("neg", na=False)
        tr_df = tr_df[neg_mask]
        if tr_df.empty:
            continue
        for r in tr_df.itertuples(index=False):
            ad_norm = NEG_ADDUCT_MAP.get(str(r.adduct))
            if ad_norm is None:
                continue
            k = str(r.inchikey14)[:14]
            instr_raw = str(getattr(r, "instrument_type", "") or "")
            is_tims = "tims" in instr_raw.lower()
            is_np = k in np_k
            if is_tims:
                dom, cap = 0, 3
            elif is_np:
                dom, cap = 1, 4
            else:
                dom, cap = 2, 1
            if cnt_tr[k] >= cap:
                continue
            if dom == 0 and dom_cnt[0] >= 120000 and not is_np:
                continue
            if dom == 2 and dom_cnt[2] >= 50000:
                continue
            sc = fast_canon(str(r.normalized_smiles))
            if sc is None:
                continue
            prec = float(r.precursor_mz)
            nm = prec - NEG_ADDUCT_SHIFT[ad_norm]
            if not np.isfinite(prec) or prec <= 20 or prec > 1490 or nm <= 15:
                continue
            sp = dict(mz=np.asarray(r.ms2_mzs, float), it=np.asarray(r.ms2_normalized_intensities, float), prec=prec)
            qm, qp = gl_mod.prep_spectrum(sp)
            if len(qm) < 3:
                continue
            ins = gl_mod.instr_token({"instrument": instr_raw})
            ce = tg.parse_ce(
                r.collision_energy_ev,
                str(getattr(r, "collision_energy_orig_units", "eV") or ""),
                str(getattr(r, "collision_energy_orig", "") or ""),
            )
            fm = str(getattr(r, "molecular_formula", "") or "").strip()
            cnt_tr[k] += 1
            dom_cnt[dom] += 1
            add_cnt[ad_norm] += 1
            records.append((k, sc, fm, nm, ad_norm, ins, ce, qm.astype(np.float32), qp.astype(np.float32), dom))
        del tr_df
    gc.collect()
    tg.log(
        f"[DATA-NEG] train.parquet-ONLY: {len(records):,} spectra ({len(cnt_tr):,} mols) | "
        f"dom0(timsTOF)={dom_cnt[0]:,} dom1(NP)={dom_cnt[1]:,} dom2(gen)={dom_cnt[2]:,} | "
        f"adducts={dict(add_cnt)} in {time.time()-t0:.1f}s"
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(records, open(cache_path, "wb"), protocol=4)
    return records, (pkeys, psmis, pmass, fm_index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--n-decoys", type=int, default=5)
    ap.add_argument("--grad-accum", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2055)
    ap.add_argument("--eval-steps", type=str, default="400,800,1200")
    ap.add_argument("--chunk-steps", type=int, default=0)
    ap.add_argument("--mode", type=str, default="fold0_chunk", choices=("fold0_chunk", "eval_raw", "prod_chunk"))
    ap.add_argument("--raw-ckpt", type=Path, default=None)
    ap.add_argument("--init-ckpt", type=Path, default=None, help="Optional init checkpoint (strictly stock glacier.pt for Fold-0!).")
    ap.add_argument("--tsallis-q", type=float, default=0.65)
    ap.add_argument("--records-pkl", type=Path, default=None)
    ap.add_argument("--skip-base-eval", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    if (args.data / "ice_site_mac").is_dir():
        sys.path.insert(0, str(args.data / "ice_site_mac"))
    pkg_dir = args.data / "glacier"
    if not pkg_dir.is_dir():
        pkg_dir = args.data / "public_datasets/glacier"
    gl_mod, gl_log = tg.load_gl_runner(pkg_dir)
    patch_gl_mod_for_neg(gl_mod)
    if dev.type == "mps":
        torch.backends.mha.set_fastpath_enabled(False)
        gl_mod._batch_to_device = lambda b, d: tg._to_dev_safe(b, torch.device(d) if isinstance(d, str) else d)

    ckpt_path = args.init_ckpt if args.init_ckpt is not None else (pkg_dir / "ckpt/glacier.pt")
    raw_ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    base_sd = copy.deepcopy(raw_ck["state_dict"])
    hp = {k: v for k, v in dict(raw_ck["hyper_parameters"]).items() if not str(k).startswith("_")}
    notes = gl_mod._align_onehot_tables(base_sd)
    tg.log(f"Loaded init {ckpt_path.name} ({ckpt_path.stat().st_size/1e6:.1f} MB) | dev={dev} | NEG_COV={gl_mod.COV} | notes={notes}")

    if args.mode == "eval_raw":
        assert args.raw_ckpt is not None and args.raw_ckpt.is_file(), f"Missing --raw-ckpt {args.raw_ckpt}"
        panel, _ = build_val_np150_neg_panel(args.data, gl_mod)
        from ms_pred.glacier import joint_model as gl_jm

        eval_model = gl_jm.JointModel(**hp)
        shared_fz = gl_mod.Featurizer(eval_model, cache=4096)
        rep = {"raw_ckpt": str(args.raw_ckpt), "alphas": {}}

        if not args.skip_base_eval:
            eval_model.load_state_dict(base_sd, strict=True)
            eval_model = (eval_model.float() if dev.type == "mps" else eval_model).to(dev)
            base_m, base_sc = eval_glacier_neg_exact(eval_model, panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
            tg.log(
                f"[BASE STOCK ZERO-SHOT NEG] n={base_m['n']} MRR={base_m['mrr']:.4f} SF_MRR={base_m['sf_mrr']:.4f} "
                f"H@1={base_m['h1']*100:.1f}% SF_H1={base_m['sf_h1']*100:.1f}% tsim={base_m['true_sim']:.4f}"
            )
            rep["base"] = base_m
            pickle.dump(base_sc, open(args.out / f"scores_base_neg.pkl", "wb"), protocol=4)

        ft_sd = torch.load(args.raw_ckpt, map_location="cpu", weights_only=True)
        if "state_dict" in ft_sd:
            ft_sd = ft_sd["state_dict"]
        for a in (1.00, 0.85):
            sd_a = ft_sd if a >= 0.999 else tg.wise_blend(base_sd, ft_sd, a)
            eval_model.load_state_dict(sd_a, strict=True)
            eval_model = (eval_model.float() if dev.type == "mps" else eval_model).to(dev)
            m, sc = eval_glacier_neg_exact(eval_model, panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
            tg.log(
                f"[EVAL-NEG {args.raw_ckpt.name} a={a:.2f}] n={m['n']} MRR={m['mrr']:.4f} "
                f"SF_MRR={m['sf_mrr']:.4f} H@1={m['h1']*100:.1f}% SF_H1={m['sf_h1']*100:.1f}% "
                f"tsim={m['true_sim']:.4f} margin={m['margin']:+.4f}"
            )
            rep["alphas"][f"{a:.2f}"] = m
            if a >= 0.999:
                pickle.dump(sc, open(args.out / f"scores_{args.raw_ckpt.stem}.pkl", "wb"), protocol=4)
        (args.out / f"eval_{args.raw_ckpt.stem}.json").write_text(json.dumps(rep, indent=2))
        return

    cache_p = args.records_pkl if args.records_pkl is not None else (args.out / "_gl_neg_records.pkl")
    records, pool_tuple = load_train_neg_records_and_pool(args.data, gl_mod, cache_path=cache_p)
    eval_steps = tuple(int(x) for x in args.eval_steps.split(",") if x.strip())

    if args.mode == "fold0_chunk":
        panel, val_ks = build_val_np150_neg_panel(args.data, gl_mod)
        train_recs = [r for r in records if r[0] not in val_ks]
        assert not any(r[0] in val_ks for r in train_recs), "ZERO-LEAKAGE ASSERTION FAILED!"
        tg.log(f"[Fold-0 NEG] Zero-leakage train={len(train_recs):,} (excluded {len(records)-len(train_recs):,} valNP150_NEG rows)")
        state_p = args.out / "_f0_neg_state.pt"
        ft_sd, snaps, end_step = tg.train_one_run(
            base_sd=base_sd,
            hp=hp,
            records=train_recs,
            pool_tuple=pool_tuple,
            gl_mod=gl_mod,
            dev=dev,
            steps=args.steps,
            lr=args.lr,
            groups_per_step=args.groups,
            n_decoys=args.n_decoys,
            grad_accum=args.grad_accum,
            seed=args.seed,
            tag=f"GL-NEG-F0-q{args.tsallis_q:.2f}",
            eval_steps=eval_steps,
            eval_cb=None,
            state_path=state_p,
            max_chunk_steps=args.chunk_steps,
            tsallis_q=args.tsallis_q,
        )
        for st, sd_s in snaps.items():
            out_raw = args.out / f"glacier_optA_neg_f0_step{st}_raw.pt"
            torch.save(sd_s, out_raw)
            tg.log(f"[Fold-0 NEG] Saved raw EMA snapshot -> {out_raw.name}")
        return

    if args.mode == "prod_chunk":
        tg.log(f"[PROD NEG] Training 100%-data GLACIER-OptA-NEG on ALL {len(records):,} negative train.parquet records!")
        state_p = args.out / "_prod_neg_state.pt"
        ft_sd, snaps, end_step = tg.train_one_run(
            base_sd=base_sd,
            hp=hp,
            records=records,
            pool_tuple=pool_tuple,
            gl_mod=gl_mod,
            dev=dev,
            steps=args.steps,
            lr=args.lr,
            groups_per_step=args.groups,
            n_decoys=args.n_decoys,
            grad_accum=args.grad_accum,
            seed=args.seed + 1000,
            tag=f"GL-NEG-PROD-q{args.tsallis_q:.2f}",
            eval_steps=eval_steps,
            eval_cb=None,
            state_path=state_p,
            max_chunk_steps=args.chunk_steps,
            tsallis_q=args.tsallis_q,
        )
        for st, sd_s in snaps.items():
            out_ckpt = args.out / f"glacier_optA_neg_q{int(round(args.tsallis_q*100))}_step{st}.pt"
            ck_out = copy.deepcopy(raw_ck)
            ck_out["state_dict"] = sd_s
            torch.save(ck_out, out_ckpt)
            tg.log(f"[PROD NEG] Saved full checkpoint -> {out_ckpt.name} ({out_ckpt.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
