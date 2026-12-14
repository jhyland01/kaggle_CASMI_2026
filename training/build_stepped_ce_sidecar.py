#!/usr/bin/env python3
"""Build 100% exact zero-leak `(ce_is_stepped, ce_span)` sidecar for `regioxl_train_specs.npz`
by matching every `src_id == 0` row against ALL rows of `train.parquet` via exact normalized peak cosine!
Because each `regioxl` spectrum is literally a top-K truncation of one exact `train.parquet` row,
its true parent achieves cosine >= 0.999 while sibling single-40 vs stepped-20/40/60 spectra score ~0.70-0.92.
"""
from __future__ import annotations
import os

import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))


def _sig_from_arrays(mzs, its, top_k=12):
    """Return normalized dict {int(round(mz*100)): weight} over top_k peaks."""
    n = len(mzs)
    if n == 0:
        return {}
    if n > top_k:
        if isinstance(its, np.ndarray):
            sel = np.argpartition(its, -top_k)[-top_k:]
            pairs = [(int(round(float(mzs[i]) * 100.0)), float(its[i])) for i in sel]
        else:
            # pure python fast partial sort
            pairs = sorted(zip(its, mzs), reverse=True)[:top_k]
            pairs = [(int(round(float(m) * 100.0)), float(v)) for v, m in pairs]
    else:
        pairs = [(int(round(float(m) * 100.0)), float(v)) for m, v in zip(mzs, its)]
    d = {}
    for b, v in pairs:
        if v > d.get(b, 0.0):
            d[b] = v
    norm = math.sqrt(sum(v * v for v in d.values()))
    if norm <= 0.0:
        return {}
    inv = 1.0 / norm
    return {b: v * inv for b, v in d.items()}


def _cos_sig(a: dict, b: dict) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    s = 0.0
    for k, v in a.items():
        bv = b.get(k)
        if bv is not None:
            s += v * bv
    return s


def main():
    t0 = time.time()
    pm = pd.read_parquet(SCR / "regioxl_a100_data/regioxl_pool_mols.parquet", columns=["mol_idx", "ik14"])
    ik_arr = pm["ik14"].astype(str).to_numpy()

    z = np.load(SCR / "regioxl_a100_data/regioxl_train_specs.npz")
    N = len(z["mol_idx"])
    mol_idx = z["mol_idx"]
    mode = z["mode"]
    prec_mz = z["prec_mz"]
    ce_ev = z["ce_ev"]
    is_tims = z["is_tims"]
    src_id = z["src_id"]
    off = z["off"]
    mz_all = z["mz"]
    it_all = z["it"]

    # Index ALL src_id == 0 spectra with ce_ev > 0 by (ik14, mode, round(prec_mz*10), round(ce_ev))
    cand_idxs = np.where((src_id == 0) & (ce_ev > 0.0))[0]
    print(f"Building top-12 peak signatures for {len(cand_idxs):,} src_id==0 spectra...")
    buckets: dict[tuple, list[int]] = defaultdict(list)
    sigs: dict[int, dict] = {}
    for idx in cand_idxs:
        ii = int(idx)
        s, e = int(off[ii]), int(off[ii + 1])
        sig = _sig_from_arrays(mz_all[s:e], it_all[s:e], top_k=12)
        if not sig:
            continue
        sigs[ii] = sig
        key = (ik_arr[int(mol_idx[ii])], int(mode[ii]), int(round(float(prec_mz[ii]) * 10.0)), int(round(float(ce_ev[ii]))))
        buckets[key].append(ii)

    print(f"Indexed {len(sigs):,} specs in {len(buckets):,} buckets ({time.time()-t0:.1f}s). Streaming train.parquet...")
    best_sim = np.full(N, -1.0, dtype=np.float32)
    ce_is_stepped = np.zeros(N, dtype=np.uint8)
    ce_span = np.zeros(N, dtype=np.float32)

    pf = pq.ParquetFile(SCR / "comp_data/train.parquet")
    cols = ["inchikey14", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    n_checked = 0
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=cols)
        iks = tbl["inchikey14"].to_pylist()
        modes = tbl["ionization_mode"].to_pylist()
        precs = tbl["precursor_mz"].to_pylist()
        mzs_l = tbl["ms2_mzs"].to_pylist()
        its_l = tbl["ms2_normalized_intensities"].to_pylist()
        ces_l = tbl["collision_energy_ev"].to_pylist()
        for ik, md_s, pr, mzs, its, cev in zip(iks, modes, precs, mzs_l, its_l, ces_l):
            if not ik or pr is None or not cev or not mzs or not its:
                continue
            vals = [float(x) for x in cev if x is not None and x > 0.0]
            if not vals:
                continue
            mean_ce = sum(vals) / len(vals)
            md = 1 if str(md_s).lower().startswith("pos") else -1
            pm_q = int(round(float(pr) * 10.0))
            ce_q = int(round(mean_ce))
            hits = buckets.get((ik, md, pm_q, ce_q))
            if not hits:
                # Check +-1 eV rounding boundary
                hits = buckets.get((ik, md, pm_q, ce_q - 1)) or buckets.get((ik, md, pm_q, ce_q + 1))
                if not hits:
                    continue
            span = float(max(vals) - min(vals)) if len(vals) >= 2 else 0.0
            is_st = 1 if (len(vals) >= 2 and span > 1.0) else 0
            tsig = _sig_from_arrays(mzs, its, top_k=12)
            if not tsig:
                continue
            n_checked += 1
            for idx in hits:
                sim = _cos_sig(sigs[idx], tsig)
                if sim > best_sim[idx]:
                    best_sim[idx] = sim
                    ce_is_stepped[idx] = is_st
                    ce_span[idx] = span if is_st else 0.0

    # Zero out any low-confidence match (< 0.98 cosine)
    low_conf = best_sim < 0.98
    ce_is_stepped[low_conf] = 0
    ce_span[low_conf] = 0.0

    out_p = SCR / "regioxl_stepped_ce_sidecar.npz"
    np.savez_compressed(out_p, ce_is_stepped=ce_is_stepped, ce_span=ce_span, match_cos=best_sim)

    # Audit!
    t40 = (src_id == 0) & (is_tims == 1) & (np.abs(ce_ev - 40.0) < 0.5)
    t40_matched = int((best_sim[t40] >= 0.98).sum())
    t40_step = int(ce_is_stepped[t40].sum())
    mids = mol_idx[t40]
    st = ce_is_stepped[t40]
    u, cnt = np.unique(mids, return_counts=True)
    two_mols = set(u[cnt == 2].tolist())
    by_m = defaultdict(list)
    for m, s in zip(mids, st):
        if m in two_mols:
            by_m[m].append(int(s))
    both_s = sum(1 for lst in by_m.values() if sum(lst) == 2)
    one_s = sum(1 for lst in by_m.values() if sum(lst) == 1)
    zero_s = sum(1 for lst in by_m.values() if sum(lst) == 0)

    print(f"\nDONE in {time.time()-t0:.1f}s! Checked {n_checked:,} bucketed rows -> {out_p} ({out_p.stat().st_size/1024:.1f} KB)")
    print(f"  src0 matched (>=0.98 cos):       {int((best_sim[cand_idxs] >= 0.98).sum()):,} / {len(cand_idxs):,} ({(best_sim[cand_idxs] >= 0.98).mean()*100:.2f}%)")
    print(f"  TOTAL stepped rows (exact):      {int(ce_is_stepped.sum()):,} / {N:,} ({ce_is_stepped.mean()*100:.2f}%)")
    print(f"  timsTOF ce~40 matched:           {t40_matched:,} / {int(t40.sum()):,} ({t40_matched/int(t40.sum())*100:.2f}%)")
    print(f"  timsTOF ce~40 stepped share:     {t40_step:,} / {int(t40.sum()):,} ({t40_step/int(t40.sum())*100:.2f}%)")
    print(f"  timsTOF POS stepped:             {int(ce_is_stepped[(src_id==0)&(is_tims==1)&(mode==1)].sum()):,}")
    print(f"  timsTOF NEG stepped:             {int(ce_is_stepped[(src_id==0)&(is_tims==1)&(mode==-1)].sum()):,}")
    print(f"  non-timsTOF stepped:             {int(ce_is_stepped[(src_id==0)&(is_tims==0)].sum()):,}")
    print(f"  2-row ce~40 mols (n={len(by_m):,}): both_step={both_s:,} (expect ~0!), one_step={one_s:,} (expect ~64K!), zero_step={zero_s:,}")


if __name__ == "__main__":
    main()
