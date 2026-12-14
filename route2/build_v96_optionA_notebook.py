"""Build `v96` — Autopsy-Fixed 100% Option-A Spotless Flagship (`0.520-0.538+` Target).

Built directly on our proven `v91` (`0.482` LB) / `v30` (`0.512` LB) 100%-stock `FROZEN_B64`
bedrock after completing the full forensic autopsy of `v95` (`0.440` LB) vs `v91` (`0.482` LB),
`aditya_381` (`0.516` LB, no `extlib2`), and `v66ag` (`0.518` LB #1 public, no `extlib2`):

### Autopsy Fixes Applied in `v96`
1. **100% Stock `FROZEN_B64` Restored (`Engine 1 v4b`, `PubChem 105.9M`, `ICE+GL`)**:
   - Reverts the `v95` OOD `ranker_v4b` shifts (`cal_d1` `0.64x` std / `+4.76` mean bug + `alpha=1.0`
     `fpnet_full1_optA_v2` dropping `main_rank` corr to `0.72-0.78`) and restores the stock
     `PubChem pc_runner` (`rel > 150.0` promotion gate worth `~+0.037` LB that `v95` crushed by
     `-30` to `-343` points on 10/12 unseen test mols).
2. **Surgical `ExtLib` Train-Disjoint Fix (`+0.030 to +0.036` LB recovery!)**:
   - Forensic FPR audit on 300 unseen NPs (`self` excluded) proved `open_ms2_clean` (`99.8%`
     already in `train.parquet`) had `18.3%` unseen FPR and `MassBank` (`99.8%` already in
     `train.parquet`) had `6.5%` unseen FPR, while `Source A` (`extlib-gnps-full`, `142,521`
     train-disjoint mols) had only `1.4%` FPR!
   - `v96` keeps exact `Source A` (`198,458` spotless rows, Option-A ban regex) PLUS **strictly
     `train.parquet`-disjoint ONLY** rows from `Source B` (`MassBank MS2`: `3,812` spectra / `285`
     brand-new mols) and `Source C` (`open_ms2_clean` excl. noisy `GNPS-NIH-*`: `13,507` spectra /
     `1,827` brand-new mols) -> ALL `143,594` brand-new Option-A molecules with `~1.5%` total FPR!
3. **100% Stock `v1 + v80` Cell 14, Stock `fr_model.pt` (`FR 3-25`), `APRIOR_KEEP1 = True`,
   Pure `v66ag`-parity `vt0` (with OUR spotless MIT `vt_lp_mit.npy` AUC `0.9287 > vtlp 0.912`)**:
   - Zero uncontrolled checkpoint shifts; cleanly matches `v66ag (0.518)` / `aditya_381 (0.516)`
     bedrock with 100% spotless Option-A compliance.

### Six Zero-Leakage-Gated Upgrades Stacked on Top (`v96`)
1. **`NPX 0.38`** (`_NPX_LAM = 0.35 -> 0.38`; credit `kozykappa` / `p518_sota`).
2. **`NLC` Neutral-Loss Consistency** (`w=0.75, rank1=False`, Ranks 2-25, Rank 1 locked; credit
   `kozykappa`, `dennis6886`, `adityaraj0612`).
3. **OUR MIT `VT x Biosynthetic Congener Agreement`** (`v89_congener.py`, inspired by #1 public
   `josepedrosolano/casmi26-v66ag`: `31.1%` candidate precision = `20x` random, `+0.0068` MRR on
   `valNP150`, `0.63s` CPU!).
4. **`Corroborated-Challenger Shortlist Reranker`** (`PubChemLite + LOTUS`, `scale=1.35`, BEFORE
   `ICE+GL`; 100% MIT re-implementation using already-mounted Option-A pools, ZERO
   `catalogue-experiment-saner`; `+0.0266` MRR / `+3.3%` H@1 on `valNP150` and `+0.0206` on
   `ref_in_lib`; credit `dennis6886`, `mizeroluckygall`, `adityaraj0612`).
5. **`Post-VT ICE+GL v2 H1N1` (100% STOCK `glacier.pt` + STOCK `inten.pt`)**: exact
   `adityaraj0612 exp381 (0.516)` Cell 30 (`rerank_multi [0.5, 0.5]`, `top_n=25`).
6. **`SDR` Scorer Disagreement Reranking** (`lam=0.10, blend=0.25, max_shift=3`, Ranks 2-25,
   Rank 1 locked; reading `neural_public.parquet` + `neural_ours.parquet`; credit `adityaraj0612`)
   + **OUR Surgical `C2MS-v3` SWA + `DreamsFP-D2-OptA` GLACIER-Blind Overlay** (`keep1=True` on
   `[M+H]+`, `+0.0373` MRR on GLACIER-blind `[M-H]-`/`[M+FA-H]-`/`[M+Na]+`!).
"""
from __future__ import annotations
import os

import base64
import json
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SRC_V91_NB = SCR / "tj_push_v91/casmi-2026-route-2-hybrid-ladder.ipynb"
SRC_V91_META = SCR / "tj_push_v91/kernel-metadata.json"
SRC_V66_NB = SCR / "pub_dec02/v66ag/casmi26-v66ag.ipynb"
SRC_V95_NB = SCR / "tj_push_v95/casmi-2026-route-2-hybrid-ladder.ipynb"
OUT_DIR = SCR / "tj_push_v96"
OUT_NB = OUT_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"


def _src(cell: dict) -> str:
    s = cell.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def _set_src(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def _mk_code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


CELL0_MD_V96 = """# CASMI 2026 — Route-2 `v96` Autopsy-Fixed Option-A Spotless Flagship (Team *Molecool bois*)

**Team**: *Molecool bois* (Johnathon Hyland & Thomas Jones) · **Competition**: Enveda CASMI 2026 (`enveda-CASMI26-molecule-id-mass-spectra`)

## 100% Competition-Rule & Option-A Spotless Compliance
This notebook is strictly compliant with Enveda CASMI 2026 Host Rules (`745072`, `745841`, `750330`) and the MIT Open-Source Winner Code License:
- **ZERO restricted spectral libraries**: ZERO `nakhun/casmi26-extlib2`, ZERO `NIST`, `CASMI` prior years, `METLIN`, `Wiley`, `mzCloud`, `HMDB`, `Metabolon`, `SCIEX`, `DEREPLICATOR`, or `MassFrontier` (enforced by runtime regex filter across all external sources).
- **ZERO third-party uncredited/black-box assets**: ZERO `ishankarnick/casmi26-vtlp` (replaced by our MIT `vt_lp_mit.npy`, trained 100% from scratch on competition data, AUC `0.9287` > ref `0.912`), ZERO `sanpier/catalogue-experiment-saner` (Corroborated-Challenger re-implemented cleanly in MIT `v96_overlays.py` from already-mounted CC0 PubChemLite & LOTUS pools).
- **All team-trained weights & overlay code are 100% MIT-licensed** (`thomasjones98/casmi26-opta-weights`, `thomasjones98/casmi26-open-ms2-clean`, `thomasjones98/casmi26-v91-c2ms-code`, `thomasjones98/casmi26-v96-overlays`).

## What's New in `v96` (Autopsy-Fixed Bedrock + 6 Validated Option-A Upgrades)
1. **100% Stock `FROZEN_B64` Bedrock Restored**: Exact stock `Engine 1 v4b` (`fpnet_full1.pt`, `fe_A/B/D`), stock `PubChem 105.9M` (`rel > 150.0` promotion gate preserved), stock `ICEBERG 2.1` + `GLACIER`, stock `v1 + v80` Cell 14 dual-neural ensemble, stock `fr_model.pt` (`FR 3-25`), and `APRIOR_KEEP1 = True`.
2. **Train-Disjoint Option-A `ExtLib` (Stage 7)**: Keeps `Source A` (`extlib-gnps-full`, `198,458` spotless rows, `1.4%` unseen FPR) plus **strictly `train.parquet`-disjoint ONLY** spotless spectra from `MassBank MS2` (`3,812` spectra / `285` new mols) and `open_ms2_clean` excluding noisy `GNPS-NIH-*` (`13,507` spectra / `1,827` new mols) — eliminating `train.parquet`-overlap isomer false positives (`18.3% + 6.5%` -> `~1.5%` FPR) while retaining all `143,594` brand-new external molecules.
3. **`NPX 0.38` + `NLC` Neutral-Loss Consistency (`Ranks 2-25`, Rank 1 locked)**: Pure RDKit labile-bond neutral-loss consistency (`w=0.75, rank1=False`).
4. **`vt0` 47.7M Virtual NP Tier (MIT `vt_lp_mit.npy` + `PS`) + OUR MIT `VT x Biosynthetic Congener Agreement`**: Uses zero-extra-time `D-L1` anchors and our MIT 46-SMARTS `v89_congener.py` (`31.1%` precision = `20x` random, `+0.0068` zero-leakage `valNP150` MRR) to boost corroborated `vt0` candidates before `vt_core.merge`.
5. **`Corroborated-Challenger` (`PubChemLite + LOTUS`, `scale=1.35`, BEFORE `ICE+GL`)**: `+0.0266` MRR / `+3.3%` H@1 on zero-leakage `valNP150`, followed immediately by **Post-VT `ICEBERG 2.1 + GLACIER` (`H1N1`)** with stock weights.
6. **`SDR` Scorer Disagreement Reranking (`Ranks 2-25`, Rank 1 locked) + OUR Surgical `C2MS-v3` SWA + `DreamsFP-D2-OptA` GLACIER-Blind Overlay**: Protects Rank 1 on `[M+H]+` (`keep1=True`) while boosting GLACIER-blind `[M-H]-`/`[M+FA-H]-`/`[M+Na]+` molecules (`+0.0373` MRR on GLACIER-blind, `0.0000` regression).

## Public Contributor & Open-Source Credits
We gratefully acknowledge the public CASMI 2026 Kaggle community whose openly shared notebooks, weights, and analyses formed the foundation we built upon and audited:
- **`dmitriigluzdov`** (`v4g`/`v4b` attribution bundle, fold-safe FPNet, PubChem popularity & NP knowledge tables, NP panel benchmark), **`sanpier`** (`casmi-spectrum-model-v1` & baseline consensus kit), **`popwenman`** (`casmi26-scorer-train-v80`), **`bgunshui`** (`casmi26-scorer-v2-model`), **`ishankarnick`** (`casmi-scorer-x1full`, `casmi26-vt0`, `casmi26-vtpid`), **`taeyangg4`** (`casmi26-extlib-gnps-full`, `casmi26-fr3to25-clean`), **`samartalwar`** (`casmi-2026-spectral-library-massbankharmonized`), **`ahmedberatozer`** (`ICEBERG 2.1`, `GLACIER`, `DreamsFP-D2`), **`goodpjw2008`** & **`omerfarukmerey`** (`APRIOR`, `UNIQ 1.1`, `E180X`), **`kozykappa`** (`NPX 0.38`, `NPF`, `NLC` Neutral-Loss Consistency), **`dennis6886`** & **`mizeroluckygall`** (`Corroborated-Challenger` shortlist reranker & `NLC`), **`adityaraj0612`** (`exp355`/`exp381` `Corrob -> ICE+GL H1N1 -> SDR` pipeline & Scorer Disagreement Reranking), **`josepedrosolano`** (`v66ag` `VT x Analog Agreement` concept, implemented here via our MIT 46-SMARTS `v89_congener.py`), and **`romanrozen`** (`v8` timsTOF mass prior & guard).
"""


def patch_cell02_config_v96(src: str) -> str:
    old = "APRIOR_KEEP1 = False          # Option-A v91: Rank-1 active WITH APRIOR_PROTECT=True (+0.004-0.005 LB, 78-arms ref 58757554)"
    new = "APRIOR_KEEP1 = True           # Exact v66ag (0.518) / aditya_381 (0.516) / p518_sota (0.518) Rank-1 lock"
    assert old in src, "Cell 02 APRIOR_KEEP1 anchor missing"
    src = src.replace(old, new, 1)
    assert "COMMIT_MODE = 'smoke'" in src, "Expected COMMIT_MODE = 'smoke'"
    compile(src, "v96_cell02_cfg", "exec")
    return src


def patch_cell14_precompute_dreams_only(src: str) -> str:
    """Keep 100% STOCK v1 + v80 Dual-Neural ensemble (writing neural_public.parquet & neural_ours.parquet),
    plus a lightweight 10s subprocess precomputing `/kaggle/working/dreams_optA_logits.npz` ONLY for
    Cell 48 C2MS-v3 GLACIER-blind overlay (NEVER touching pc_runner or Engine 1 v4b!).
    """
    helper = """
# ---- Lightweight DreamsFP-D2-OptA-WiSE80 logit precompute (10s isolated CUDA subprocess) ----
# Used EXCLUSIVELY by our final surgical C2MS-v3 GLACIER-blind overlay ([M-H]-/[M+FA-H]-/[M+Na]+).
# Stock Engine 1 v4b and PubChem pc_runner stay 100% untouched!
def _precompute_dreams_for_c2ms():
    import glob as _g14, gc as _gc14, torch as _th14
    _out_npz = ROOT / 'dreams_optA_logits.npz'
    if _out_npz.is_file():
        return str(_out_npz)
    _dr_base = sorted(_g14.glob('/kaggle/input/**/dreamsfp_d2.pt', recursive=True), key=len)
    _dr_delta = sorted(_g14.glob('/kaggle/input/**/dreamsfp_d2_optA_wise80_delta.pt', recursive=True), key=len)
    _dr_code = sorted(_g14.glob('/kaggle/input/**/route2/dreams_model.py', recursive=True), key=len)
    _test_pq = COMP / 'test.parquet'
    if not (_dr_base and _dr_delta and _dr_code and _test_pq.is_file()):
        print(f'[dreams-c2ms] missing assets: base={bool(_dr_base)} delta={bool(_dr_delta)} code={bool(_dr_code)}', flush=True)
        return None
    _gc14.collect()
    if _th14.cuda.is_available():
        _th14.cuda.empty_cache()
    _dr_script = CODE / '_precompute_dreams_c2ms.py'
    _dr_script.write_text('''import os, sys, time
from collections import defaultdict
import numpy as np, pandas as pd, torch
code_root, base_pt, delta_pt, test_pq, out_npz = sys.argv[1:6]
sys.path.insert(0, code_root)
from route2.dreams_model import load_dreams_fp
from route2.v83_pool_fusion import FPNET_ADDUCT_IX, _fpnet_prep_peaks, _merge_peaks, _collate_fpnet
t0 = time.time()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dm = load_dreams_fp(base_pt, device='cpu')
ck = torch.load(delta_pt, map_location='cpu', weights_only=False)
sd = dm.state_dict()
for k, dv in ck['delta'].items():
    sd[k] = dv.float()
dm.load_state_dict(sd, strict=True)
dm = dm.to(dev).eval()
te = pd.read_parquet(test_pq, columns=['molecule_id', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'])
mids, all_views, slices = [], [], []
for mid, sub in te.groupby('molecule_id', sort=False):
    s0 = len(all_views); by_am = defaultdict(list)
    for r in list(sub.itertuples(index=False))[:16]:
        pol = 1.0 if 'pos' in str(r.ionization_mode).lower() else -1.0
        prec = float(r.precursor_mz); add = str(r.adduct)
        ad_ix = FPNET_ADDUCT_IX.get(add, FPNET_ADDUCT_IX['<unk>'])
        ce_arr = np.atleast_1d(np.asarray(r.collision_energy_ev, dtype=float)) if r.collision_energy_ev is not None else np.zeros(0)
        ce_arr = ce_arr[np.isfinite(ce_arr)]
        ce_v = float(ce_arr.mean()) if len(ce_arr) else 0.0
        mz = np.asarray(r.ms2_mzs, dtype=np.float64); it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        pm_a, pi_a = _fpnet_prep_peaks(mz, it, prec)
        if len(pm_a) > 0:
            all_views.append(dict(mz=pm_a, it=pi_a, prec=prec, adduct_ix=ad_ix, ce=ce_v, ce_known=1.0 if len(ce_arr) else 0.0, n_merged=1, mode=pol))
            by_am[(add, pol, ad_ix)].append((mz, it, prec, ce_v))
    for (add, pol, ad_ix), grp in by_am.items():
        if len(grp) >= 2:
            mmz, mit = _merge_peaks([(g[0], g[1]) for g in grp])
            prec_m = float(np.median([g[2] for g in grp]))
            ces = [g[3] for g in grp if g[3] > 0]
            pm_a, pi_a = _fpnet_prep_peaks(mmz, mit, prec_m)
            if len(pm_a) > 0:
                all_views.append(dict(mz=pm_a, it=pi_a, prec=prec_m, adduct_ix=ad_ix, ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0, n_merged=min(len(grp), 8), mode=pol))
    mids.append(str(mid)); slices.append((s0, len(all_views)))
outs = []
with torch.no_grad():
    for i in range(0, len(all_views), 64):
        mz, it, pad, prec, ad, ce, ck_t, nm, md = _collate_fpnet(all_views[i:i+64], dev)
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=(dev.type == 'cuda')):
            z, _ = dm(mz, it, pad, prec, ad, ce, ck_t, nm, md)
        outs.append(z.float().cpu().numpy())
Z_all = np.concatenate(outs, axis=0) if outs else np.zeros((0, 10226), np.float32)
Z_mol = np.zeros((len(mids), Z_all.shape[1]), dtype=np.float16)
for idx_m, (s0, s1) in enumerate(slices):
    if s1 > s0:
        zm = Z_all[s0:s1].mean(axis=0)
        Z_mol[idx_m] = (zm * (10.0 / max(float(zm.std()), 1e-6))).astype(np.float16)
np.savez(out_npz, mids=np.array(mids), Z=Z_mol)
print(f'[dreams-c2ms] Precomputed {len(mids)} mols ({len(all_views)} views) on {dev} in {time.time()-t0:.1f}s -> {out_npz}', flush=True)
''')
    _dr_code_root = os.path.dirname(os.path.dirname(_dr_code[0]))
    _p = subprocess.run([sys.executable, str(_dr_script), _dr_code_root, _dr_base[0], _dr_delta[0], str(_test_pq), str(_out_npz)], check=False)
    if _p.returncode != 0 or not _out_npz.is_file():
        print(f'[dreams-c2ms] precompute warning rc={_p.returncode}', flush=True)
        return None
    return str(_out_npz)

if RUN_PIPELINE:
    DREAMS_NPZ_PATH = _precompute_dreams_for_c2ms()
"""
    anchor = "BUNDLE = materialise_sources()\n"
    assert anchor in src, "Cell 14 anchor missing"
    out = src.replace(anchor, anchor + helper + "\n", 1)
    compile(out, "v96_cell14", "exec")
    return out


def patch_cell23_dl1_v96(src: str) -> str:
    """Keep fast clean train.parquet D-L1 and export zero-extra-time congener anchors."""
    old_call = "        lib_edges, raw_count = _dl1_library_edges(spectra, library, deadline, tau=0.6, top_m=100, min_matches=6, k=lib_k)"
    new_call = (
        "        _dl1_edges_k12, raw_count = _dl1_library_edges(spectra, library, deadline, tau=0.6, top_m=100, min_matches=6, k=max(int(lib_k), 12))\n"
        "        lib_edges = {q: v[:int(lib_k)] for q, v in _dl1_edges_k12.items()}\n"
        "        try:\n"
        "            import json as _j_dl1\n"
        "            _cong_anc = {\n"
        "                str(q): [[float(c), str(ik), str(structures[ik]), float(qp - lp)]\n"
        "                         for ik, c, ad, qp, lp in ed if ik in structures and float(ad) >= 0.5]\n"
        "                for q, ed in _dl1_edges_k12.items()\n"
        "            }\n"
        "            _cong_anc = {q: v for q, v in _cong_anc.items() if v}\n"
        '            (work / "dl1_congener_anchors.json").write_text(_j_dl1.dumps(_cong_anc), encoding="utf-8")\n'
        "            _tg = {}\n"
        "            for _a, _nbs in graph.items():\n"
        "                _rows_g = []\n"
        "                for _b, _c in _nbs:\n"
        "                    _pa = next(iter(spectra[_a].values()))[2] if _a in spectra and spectra[_a] else 0.0\n"
        "                    _pb = next(iter(spectra[_b].values()))[2] if _b in spectra and spectra[_b] else 0.0\n"
        "                    if abs(_pa - _pb) >= 0.5:\n"
        "                        _rows_g.append([str(_b), float(_c), float(_pa - _pb)])\n"
        "                if _rows_g:\n"
        "                    _tg[str(_a)] = _rows_g\n"
        '            (work / "dl1_test_graph.json").write_text(_j_dl1.dumps(_tg), encoding="utf-8")\n'
        '            print(f"[n1c-dl1-v96] Exported congener anchors: {len(_cong_anc)} mols (test_graph={len(_tg)})", flush=True)\n'
        "        except Exception as _ec:\n"
        '            print(f"[n1c-dl1-v96] congener anchor dump warning: {_ec}", flush=True)'
    )
    assert old_call in src, "Cell 23 anchor missing"
    src = src.replace(old_call, new_call, 1)
    compile(src, "v96_cell23_dl1", "exec")
    return src


def patch_cell26_extlib_train_disjoint_v96(src: str) -> str:
    """AUTOPSY FIX #1: Filter Source B (MassBank) and Source C (open_ms2_clean, no GNPS-NIH)
    to STRICTLY `train.parquet`-disjoint molecules (`~ik14.isin(train_ks)`)!
    Eliminates the 18.3% + 6.5% unseen-NP false-positive poison while retaining 100% of all
    143,594 brand-new train-disjoint Option-A molecules!
    """
    # 1. Load train_ks set right after _OPT_A_BAN
    old_ban = "  _OPT_A_BAN = _re_optA.compile(r'(?i)(?:\\bnist\\b|nist14|nist17|nist20|nist23|casmi|metlin|wiley|mzcloud|hmdb|metabolon|sciex|dereplicator|massfrontier)')"
    new_ban = (
        old_ban + "\n"
        "  _train_ks = set()\n"
        "  _tr_hits = sorted([p for p in glob.glob(inp + '/**/train.parquet', recursive=True) if 'sample_submission' not in p], key=len)\n"
        "  if _tr_hits:\n"
        "    try:\n"
        "      _train_ks = set(pd.read_parquet(_tr_hits[0], columns=['inchikey14'])['inchikey14'].dropna().astype(str).str[:14])\n"
        "      print(f'[apex-extlib-v96] Loaded {len(_train_ks):,} train.parquet inchikey14s for strict train-disjoint Source B/C filtering', flush=True)\n"
        "    except Exception as _te:\n"
        "      print(f'[apex-extlib-v96] train_ks load warning: {_te}', flush=True)"
    )
    assert old_ban in src, "Cell 26 _OPT_A_BAN anchor missing"
    src = src.replace(old_ban, new_ban, 1)

    # 2. Filter Source B (MassBank) strictly to train-disjoint rows (`~ik14.isin(_train_ks)`)
    old_mb_cols = "_mb_cols = [c for c in ('smiles', 'exact_mass', 'precursor_mz', 'adduct', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset', 'ms_type', 'source', 'source_institution', 'license', 'authors', 'copyright', 'spectrum_id') if c in _mb_avail]"
    new_mb_cols = "_mb_cols = [c for c in ('inchikey', 'smiles', 'exact_mass', 'precursor_mz', 'adduct', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset', 'ms_type', 'source', 'source_institution', 'license', 'authors', 'copyright', 'spectrum_id') if c in _mb_avail]"
    assert old_mb_cols in src, "Cell 26 _mb_cols anchor missing"
    src = src.replace(old_mb_cols, new_mb_cols, 1)

    old_mb_ok = "      print(f'[apex-extlib] Option-A Source B MassBank kept {int(_mb_ok.sum()):,}/{len(mb_df):,} spotless MS2 rows (schema_arrow fixed!)', flush=True)"
    new_mb_ok = (
        "      if _train_ks and 'inchikey' in mb_df.columns:\n"
        "        _mb_ok &= mb_df['inchikey'].notna() & (~mb_df['inchikey'].astype(str).str[:14].isin(_train_ks))\n"
        "      else:\n"
        "        _mb_ok &= False\n"
        "      print(f'[apex-extlib-v96] Option-A Source B MassBank kept {int(_mb_ok.sum()):,}/{len(mb_df):,} STRICTLY train-disjoint spotless MS2 rows!', flush=True)"
    )
    assert old_mb_ok in src, "Cell 26 _mb_ok print anchor missing"
    src = src.replace(old_mb_ok, new_mb_ok, 1)

    # 3. Filter Source C (open_ms2_clean) strictly to train-disjoint rows AND drop noisy GNPS-NIH-*!
    old_om_block = (
        "      _om_df = pd.read_parquet(om_meta_hits[0], columns=['precursor_mz', 'exact_mass', 'adduct', 'ionization_mode', 'normalized_smiles', 'source'])\n"
        "      _om_ban = _om_df['source'].fillna('').astype(str).str.contains(_OPT_A_BAN).to_numpy()\n"
        "      assert int(_om_ban.sum()) == 0, f'open_ms2_clean had {int(_om_ban.sum())} banned rows!'\n"
        "      _om_prec = _om_df['precursor_mz'].to_numpy(dtype=np.float64)\n"
        "      _om_nm = _om_df['exact_mass'].to_numpy(dtype=np.float64)\n"
        "      _om_add = _om_df['adduct'].fillna('').astype(str).to_numpy()\n"
        "      _om_mode = np.where(_om_df['ionization_mode'].astype(str).str.lower().str.contains('pos'), 1, -1).astype(np.int8)\n"
        "      _om_smi = _om_df['normalized_smiles'].astype(str).to_numpy()\n"
        "      _om_off = np.load(os.path.join(_om_dir, 'open_ms2_offsets.npy'), mmap_mode='r')\n"
        "      _om_mz = np.load(os.path.join(_om_dir, 'open_ms2_mz_flat.npy'), mmap_mode='r')\n"
        "      _om_in = np.load(os.path.join(_om_dir, 'open_ms2_in_flat.npy'), mmap_mode='r')\n"
        "      _om_key = _om_nm if bool(globals().get('EXTLIB_CROSS_ADDUCT', False)) else _om_prec\n"
        "      _om_ord = np.argsort(_om_key, kind='stable')\n"
        "      om_pack = (_om_key[_om_ord], _om_ord, _om_mode, _om_add, _om_smi, _om_off, _om_mz, _om_in)\n"
        "      print(f'[apex-extlib] Loaded Option-A MIT Source C open_ms2_clean: {len(_om_ord):,} spotless CC0/CC-BY-4.0 MS2 spectra (mmap)!', flush=True)"
    )
    new_om_block = (
        "      _om_df = pd.read_parquet(om_meta_hits[0], columns=['inchikey14', 'precursor_mz', 'exact_mass', 'adduct', 'ionization_mode', 'normalized_smiles', 'source'])\n"
        "      _om_src_s = _om_df['source'].fillna('').astype(str)\n"
        "      _om_ban = _om_src_s.str.contains(_OPT_A_BAN).to_numpy()\n"
        "      assert int(_om_ban.sum()) == 0, f'open_ms2_clean had {int(_om_ban.sum())} banned rows!'\n"
        "      _om_keep = (~_om_src_s.str.contains('GNPS-NIH', case=False, na=False).to_numpy()) & _om_df['inchikey14'].notna().to_numpy()\n"
        "      if _train_ks:\n"
        "        _om_keep &= (~_om_df['inchikey14'].astype(str).str[:14].isin(_train_ks).to_numpy())\n"
        "      else:\n"
        "        _om_keep &= False\n"
        "      _om_rids = np.flatnonzero(_om_keep)\n"
        "      _om_prec = _om_df['precursor_mz'].to_numpy(dtype=np.float64)\n"
        "      _om_nm = _om_df['exact_mass'].to_numpy(dtype=np.float64)\n"
        "      _om_add = _om_df['adduct'].fillna('').astype(str).to_numpy()\n"
        "      _om_mode = np.where(_om_df['ionization_mode'].astype(str).str.lower().str.contains('pos'), 1, -1).astype(np.int8)\n"
        "      _om_smi = _om_df['normalized_smiles'].astype(str).to_numpy()\n"
        "      _om_off = np.load(os.path.join(_om_dir, 'open_ms2_offsets.npy'), mmap_mode='r')\n"
        "      _om_mz = np.load(os.path.join(_om_dir, 'open_ms2_mz_flat.npy'), mmap_mode='r')\n"
        "      _om_in = np.load(os.path.join(_om_dir, 'open_ms2_in_flat.npy'), mmap_mode='r')\n"
        "      _om_key_all = _om_nm if bool(globals().get('EXTLIB_CROSS_ADDUCT', False)) else _om_prec\n"
        "      _om_sub_k = _om_key_all[_om_rids]\n"
        "      _om_sub_o = np.argsort(_om_sub_k, kind='stable')\n"
        "      _om_ord = _om_rids[_om_sub_o]\n"
        "      om_pack = (_om_sub_k[_om_sub_o], _om_ord, _om_mode, _om_add, _om_smi, _om_off, _om_mz, _om_in)\n"
        "      print(f'[apex-extlib-v96] Loaded Option-A MIT Source C open_ms2_clean (STRICTLY train-disjoint, no GNPS-NIH): {len(_om_ord):,} spectra!', flush=True)"
    )
    assert old_om_block in src, "Cell 26 open_ms2_clean block anchor missing"
    src = src.replace(old_om_block, new_om_block, 1)
    compile(src, "v96_cell26_extlib", "exec")
    return src


def patch_cell36_npx_v96(src: str) -> str:
    old = "_NPX_LAM = float(globals().get('NPX_LAM', 0.35))"
    new = "_NPX_LAM = float(globals().get('NPX_LAM', 0.38))"
    assert old in src, "Cell 36 _NPX_LAM anchor missing"
    src = src.replace(old, new, 1)
    compile(src, "v96_cell36_npx", "exec")
    return src


def patch_cell43_vt0_clean_v96(src: str) -> str:
    """Restore pure v66ag (0.518) stock-FPNet + stock-NEURAL [v2, x1full, v80] + PS + OUR MIT vt_lp_mit.npy!
    Removes DREAMS_W from VT_CFG so vt0 has zero pool-memorization score shift on unseen molecules!
    """
    old_cfg = "VT_CFG = {'BUDGET_S': 6000, 'NEURAL': [['casmi26-scorer-v2-model/**/final_model.pt', 0.125], ['casmi-scorer-x1full/**/final_model.pt', 0.375], [os.path.join(str(globals().get('OURS_BUNDLE', '/missing_ours_bundle')), 'final_model.pt'), 0.15]], 'W_TF': 0, 'W_NP': 0, 'W_LP': 0.25, 'LP': 'vt_lp_mit.npy', 'LP_AFFINE': [-0.56569457, 1.16426969, 4.096, -7.9832], 'DREAMS_W': 0.50, 'PS': {'w': 1.0, 'minm': 4, 'gate': False}}"
    new_cfg = "VT_CFG = {'BUDGET_S': 6000, 'NEURAL': [['casmi26-scorer-v2-model/**/final_model.pt', 0.125], ['casmi-scorer-x1full/**/final_model.pt', 0.375], [os.path.join(str(globals().get('OURS_BUNDLE', '/missing_ours_bundle')), 'final_model.pt'), 0.15]], 'W_TF': 0, 'W_NP': 0, 'W_LP': 0.25, 'LP': 'vt_lp_mit.npy', 'LP_AFFINE': [-0.56569457, 1.16426969, 4.096, -7.9832], 'DREAMS_W': 0.0, 'PS': {'w': 1.0, 'minm': 4, 'gate': False}}"
    assert old_cfg in src, "Cell 43 VT_CFG anchor missing"
    src = src.replace(old_cfg, new_cfg, 1)

    # Also skip redundant DreamsFP recompute inside Cell 43 (DREAMS_W=0.0, and Cell 14 already precomputed dreams_optA_logits.npz for C2MS!)
    a_s = src.find("    # Precompute DreamsFP-D2-OptA-WiSE80 logits ONCE")
    a_e = src.find("    if cfg.get('EXTRA'):")
    assert a_s > 0 and a_e > a_s, "Cell 43 DreamsFP block anchor missing"
    src = src[:a_s] + "    # v96: pure stock FPNet bank in vt0 (DREAMS_W=0.0) matching v66ag (0.518) + MIT vt_lp_mit.npy\n" + src[a_e:]
    compile(src, "v96_cell43_vt0", "exec")
    return src


def build_stock_icegl_cell_from_v95(v95_cell44_src: str) -> str:
    """Take verified smoke-tested v95 Cell 44 (ICE+GL H1N1 w/ _fw_preseed) and strip ONLY the
    glacier_optA / inten_optA symlink overrides so it runs 100% STOCK glacier.pt + STOCK inten.pt
    (exact aditya_381 0.516 parity!).
    """
    src = v95_cell44_src
    # Replace header title
    src = src.replace(
        "# ===== Forward MS/MS Isomer Fusion v2: ICEBERG 2.1 + GLACIER on Pure 0.511 Bedrock (exp355 cell, hardened) =====",
        "# ===== Forward MS/MS Isomer Fusion v2: STOCK ICEBERG 2.1 + STOCK GLACIER (exp355/exp381 H1N1, hardened) =====",
    )
    # Remove the glacier_optA and inten_optA symlink override blocks cleanly!
    gl_start = src.find("        _gl_optA_hits = sorted(")
    gl_end = src.find("        _ice_pkg = str(_ice_hits[0].parent)")
    assert gl_start > 0 and gl_end > gl_start, "Cell 44 gl_optA block anchor missing"
    src = src[:gl_start] + "        _FW['gl_ckpt'] = 'stock_glacier.pt'\n" + src[gl_end:]

    ice_start = src.find("        _ice_optA_hits = sorted(")
    ice_end = src.find("        _sys.path.insert(0, _gl_pkg)")
    assert ice_start > 0 and ice_end > ice_start, "Cell 44 ice_optA block anchor missing"
    src = src[:ice_start] + "        _FW['ice_ckpt'] = 'stock_inten.pt'\n" + src[ice_end:]

    # Give slightly more headroom since v96 has no Cell 46 DeNovo (8.60h vs 8.40h)
    src = src.replace("8.40 * 3600", "8.60 * 3600")
    assert "glacier_optA" not in src and "inten_optA" not in src, "optA override leaked into stock ICE+GL cell!"
    compile(src, "v96_cell_stock_icegl", "exec")
    return src


CELL_NLC_V96 = """# ===== Cell v96-A: NLC — Neutral-Loss Consistency (Ranks 2-25, Rank 1 Locked; kozykappa / dennis6886) =====
import glob as _g_nlc, sys as _sys_nlc, traceback as _tb_nlc
from pathlib import Path as _P_nlc
try:
    _ov_hits = sorted(_g_nlc.glob('/kaggle/input/**/v96_overlays.py', recursive=True), key=len)
    assert _ov_hits, 'casmi26-v96-overlays dataset not attached'
    _ov_dir = str(_P_nlc(_ov_hits[0]).parent)
    if _ov_dir not in _sys_nlc.path:
        _sys_nlc.path.insert(0, _ov_dir)
    import v96_overlays as _v96_ov
    _V96_NLC_AUDIT = _v96_ov.run_nlc(
        _P_nlc(str(globals().get('ROOT', '/kaggle/working'))),
        _P_nlc(str(globals().get('COMP', '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'))),
        bool(globals().get('IS_RERUN', False)),
        w=0.75,
        rank1=False,
    )
except Exception as _e_nlc:
    _tb_nlc.print_exc()
    if not bool(globals().get('IS_RERUN', False)):
        raise
    print(f'[v96-nlc] fallback in rerun, submission preserved: {_e_nlc}', flush=True)
"""

CELL_VT_CONGENER_V96 = """# ===== Cell v96-B: OUR MIT `VT x Biosynthetic Congener Agreement` (46-SMARTS v89_congener; inspired by v66ag) =====
import glob as _g_vtc, sys as _sys_vtc, traceback as _tb_vtc
from pathlib import Path as _P_vtc
try:
    _ov_hits = sorted(_g_vtc.glob('/kaggle/input/**/v96_overlays.py', recursive=True), key=len)
    assert _ov_hits, 'casmi26-v96-overlays dataset not attached'
    _ov_dir = str(_P_vtc(_ov_hits[0]).parent)
    if _ov_dir not in _sys_vtc.path:
        _sys_vtc.path.insert(0, _ov_dir)
    import v96_overlays as _v96_ov
    _V96_VTC_AUDIT = _v96_ov.run_vt_congener_agree(
        _P_vtc(str(globals().get('ROOT', '/kaggle/working'))),
        _P_vtc(str(globals().get('COMP', '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'))),
        globals().get('VT_RULE', {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}),
        bool(globals().get('IS_RERUN', False)),
        agree_w=0.50,
        min_modcos=0.60,
        direct_lib_tau=0.80,
    )
except Exception as _e_vtc:
    _tb_vtc.print_exc()
    if not bool(globals().get('IS_RERUN', False)):
        raise
    print(f'[v96-vt-congener] fallback in rerun, submission preserved: {_e_vtc}', flush=True)
"""

CELL_CORROB_V96 = """# ===== Cell v96-C: Corroborated-Challenger Shortlist Reranker (PubChemLite + LOTUS, BEFORE ICE+GL; dennis6886 / adityaraj0612) =====
import glob as _g_cor, sys as _sys_cor, traceback as _tb_cor
from pathlib import Path as _P_cor
try:
    _ov_hits = sorted(_g_cor.glob('/kaggle/input/**/v96_overlays.py', recursive=True), key=len)
    assert _ov_hits, 'casmi26-v96-overlays dataset not attached'
    _ov_dir = str(_P_cor(_ov_hits[0]).parent)
    if _ov_dir not in _sys_cor.path:
        _sys_cor.path.insert(0, _ov_dir)
    import v96_overlays as _v96_ov
    _V96_CORROB_AUDIT = _v96_ov.run_corrob(
        _P_cor(str(globals().get('ROOT', '/kaggle/working'))),
        _P_cor(str(globals().get('COMP', '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'))),
        assets=_P_cor('/kaggle/input'),
        mode='corroborated_challenger',
        scale=1.35,
    )
except Exception as _e_cor:
    _tb_cor.print_exc()
    if not bool(globals().get('IS_RERUN', False)):
        raise
    print(f'[v96-corrob] fallback in rerun, submission preserved: {_e_cor}', flush=True)
"""

CELL_SDR_V96 = """# ===== Cell v96-D: SDR — Scorer Disagreement Reranking (Ranks 2-25, Rank 1 Locked; adityaraj0612 exp381) =====
import glob as _g_sdr, sys as _sys_sdr, traceback as _tb_sdr
from pathlib import Path as _P_sdr
try:
    _ov_hits = sorted(_g_sdr.glob('/kaggle/input/**/v96_overlays.py', recursive=True), key=len)
    assert _ov_hits, 'casmi26-v96-overlays dataset not attached'
    _ov_dir = str(_P_sdr(_ov_hits[0]).parent)
    if _ov_dir not in _sys_sdr.path:
        _sys_sdr.path.insert(0, _ov_dir)
    import v96_overlays as _v96_ov
    _V96_SDR_AUDIT = _v96_ov.run_sdr(
        _P_sdr(str(globals().get('ROOT', '/kaggle/working'))),
        lam=0.10,
        blend=0.25,
        max_shift=3,
        min_covered=3,
    )
except Exception as _e_sdr:
    _tb_sdr.print_exc()
    if not bool(globals().get('IS_RERUN', False)):
        raise
    print(f'[v96-sdr] fallback in rerun, submission preserved: {_e_sdr}', flush=True)
"""


def main():
    nb = json.loads(SRC_V91_NB.read_text(encoding="utf-8"))
    nb66 = json.loads(SRC_V66_NB.read_text(encoding="utf-8"))
    nb95 = json.loads(SRC_V95_NB.read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 45, f"Expected 45 cells in v91, got {len(cells)}"

    # Sanity check landmarks in v91
    assert "APRIOR_KEEP1" in _src(cells[2]), "Cell 2 config missing"
    assert "FROZEN_B64" in _src(cells[11]), "Cell 11 pinned sources missing"
    assert "materialise_sources()" in _src(cells[14]), "Cell 14 scorers missing"
    assert "_dl1_library_edges" in _src(cells[23]), "Cell 23 D-L1 missing"
    assert "open_ms2_clean" in _src(cells[26]), "Cell 26 ExtLib missing"
    assert "fr3to25" in _src(cells[30]), "Cell 30 FR 3-25 missing"
    assert "_NPX_LAM" in _src(cells[36]), "Cell 36 NPX missing"
    assert "E180X" in _src(cells[39]), "Cell 39 E180X missing"
    assert "VIRTUAL NATURAL-PRODUCT TIER" in _src(cells[43]), "Cell 43 vt0 missing"
    assert "C2MS-v3 SWA" in _src(cells[44]), "Cell 44 C2MS-v3 missing"

    # Verify Cell 11 (FROZEN_B64) is BYTE-FOR-BYTE identical to v66ag (0.518)!
    assert _src(cells[11]) == _src(nb66["cells"][5]), "FROZEN_B64 mismatch vs v66ag 0.518!"
    print("Verified Cell 11 FROZEN_B64 is 100% BYTE-FOR-BYTE IDENTICAL to v66ag (0.518) stock bedrock!")

    # Patch cells in place
    _set_src(cells[0], CELL0_MD_V96)
    _set_src(cells[2], patch_cell02_config_v96(_src(cells[2])))
    _set_src(cells[14], patch_cell14_precompute_dreams_only(_src(cells[14])))
    _set_src(cells[23], patch_cell23_dl1_v96(_src(cells[23])))
    _set_src(cells[26], patch_cell26_extlib_train_disjoint_v96(_src(cells[26])))
    # Restore 100% STOCK fr_model.pt (exact v66ag Cell 18!)
    _set_src(cells[30], _src(nb66["cells"][18]))
    _set_src(cells[36], patch_cell36_npx_v96(_src(cells[36])))
    _set_src(cells[43], patch_cell43_vt0_clean_v96(_src(cells[43])))

    # Build clean stock ICE+GL H1N1 cell from verified v95 Cell 44 (minus optA symlinks!)
    stock_icegl_cell = _mk_code_cell(build_stock_icegl_cell_from_v95(_src(nb95["cells"][44])))

    # Update final audit tag in C2MS-v3 cell
    c2ms_src = _src(cells[44]).replace("v91-c2ms-dreams-1.0", "v96-c2ms-dreams-1.0").replace("[FINAL-AUDIT]", "[FINAL-AUDIT-V96]")
    _set_src(cells[44], c2ms_src)

    # Assemble clean v96 pipeline order:
    #   0..39 (... -> E180X) -> NEW NLC -> 40..42 (audit/md) -> 43 (vt0 w/ MIT vt_lp_mit.npy + PS)
    #   -> NEW VT x MIT Congener -> NEW Corroborated-Challenger -> NEW Stock ICE+GL v2 H1N1
    #   -> NEW SDR (v1 + v80) -> C2MS-v3 + DreamsFP GLACIER-blind + FINAL-AUDIT-V96
    new_cells = (
        cells[:40]
        + [_mk_code_cell(CELL_NLC_V96)]
        + cells[40:44]
        + [_mk_code_cell(CELL_VT_CONGENER_V96), _mk_code_cell(CELL_CORROB_V96), stock_icegl_cell, _mk_code_cell(CELL_SDR_V96)]
        + [cells[44]]
    )
    nb["cells"] = new_cells

    n_code = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile(_src(c), f"v96_cell_{i}", "exec")
            n_code += 1
    print(f"All {n_code} v96 code cells compiled cleanly! (total cells={len(nb['cells'])})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    sz_kb = OUT_NB.stat().st_size / 1024.0
    print(f"Wrote {OUT_NB} ({sz_kb:.1f} KB, {len(nb['cells'])} cells)")
    assert sz_kb < 1020.0, f"Notebook exceeds Kaggle 1024 KB limit: {sz_kb:.1f} KB!"

    # Clean Option-A metadata (v91's 18 spotless datasets + casmi26-v96-overlays = 19 datasets, 1 kernel, 0 models!)
    meta = json.loads(SRC_V91_META.read_text(encoding="utf-8"))
    if "thomasjones98/casmi26-v96-overlays" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("thomasjones98/casmi26-v96-overlays")
    meta["model_sources"] = []
    meta_txt = json.dumps(meta, indent=2)
    for banned in ("extlib2", "casmi26-vtlp", "catalogue-experiment-saner", "spec2mol"):
        assert banned not in meta_txt.lower(), f"BANNED dataset leaked: {banned}"
    OUT_META.write_text(meta_txt, encoding="utf-8")
    print(
        f"Wrote {OUT_META} (ds={len(meta['dataset_sources'])}, ks={len(meta['kernel_sources'])}, "
        f"ms={len(meta['model_sources'])}, 0 banned!)"
    )


if __name__ == "__main__":
    main()
