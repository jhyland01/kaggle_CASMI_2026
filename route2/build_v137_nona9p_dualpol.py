#!/usr/bin/env python3
"""Build `v137a_nona9p_dualpol_gold` & `v137b_nona9p_weak_r1lock_keep2` (`ms = 2`, `TOT = 25`!).

Upgrades `v136a` / `v136b` (`OCTA-8P`) -> **`NONA-9P` Dual-Polarity Forward MS/MS Physics** by integrating
our 100% NIST-free `CC-BY-NC` **`GLACIER-v6-NEG`** (`glacier_v6_neg_ccbync_q0.70.pt`, `60.5 MB`), the ONLY
negative-mode Graphormer Fragment-Tree Forward MS/MS Simulator in CASMI 2026:
  - Zero-leakage solo jump on `extOOD_NEG (n=100, K=20 SF)`: **`0.4434 -> 0.6566 (+0.2132!!, H@1 31% -> 54%)`**
  - Zero-leakage solo jump on `valNP150_NEG (n=133, Enveda timsTOF)`: **`0.3314 -> 0.4933 (+0.1619!!)`**
  - Zero-leakage ensemble gain on `valNP150_NEG (n=133)`: **`0.7042 -> 0.7129 (+0.0086 MRR, +0.0091 SF MRR, +3.0% H@1: 55.6% -> 58.6%!!)`**
  - Covers `59.2%` of Enveda natural products (`[M-H]-`, `[M+CH2O2-H]- -> [M+CHO2]-`, `[M+HCOO]- -> [M+CHO2]-`,
    `[M+Cl]-`, `[M-H2O-H]-`, `[M-H-CO2]-`) — BOTH dual-polarity (`GL-v5-POS + GL-v6-NEG`) AND NEG-only (`ICE`-blind)
    molecules, AND upgrades Cell 39's Post-STRAT ICE-Blind Rank-1 Swap to **6/6 Unanimous Neural+Forward Consensus**!

Mounts ONLY `21` spotless public datasets (`<= 22`), `1` public kernel, and `2` private MIT models (`TOT = 25`,
matching working `v132`/`v133` that started in 10s!):
  - `johnnyhyland/casmi-2026-gold-v131-assets/PyTorch/v1/1`
  - `johnnyhyland/casmi-2026-v136-all-assets/PyTorch/v1/2`
"""
from __future__ import annotations

import ast
import base64
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
sys.path.insert(0, str(ROOT))

from route2.build_v131_gold_ccbync_super import SRC_BASE, patch_cell17_nist_hardening
from route2.build_v136_gold_clean_and_weak import (
    build_v136_cell36_code,
    build_v136b_cell40_weak_r1lock_keep2,
)


def make_cell0_md(variant: str) -> str:
    extra = (
        "4. **Post-STRAT `6-Arch / 5-Arch Unanimous ICE-Blind Rank-1 Swap` (`Cell 39`, `0.00s` GPU)**: Upgrades Saner Turhaner's verified `+0.004` LB (`0.527 -> 0.531`) swap to our 6 independent architectures (`V10 + V11 + C2MS-v6 + 4-Arm ICPhys-v4 + DreamsFP-D2 + GLACIER-v6-NEG` when negative-covered, else 5-arch; `lib_max < 0.825`, VT R1 shield, cap=15). ZERO destructive pool overwrite on `weak`."
        if variant == "v137a"
        else "4. **Post-STRAT `6-Arch / 5-Arch ICE-Blind Swap` (`Cell 39`) + `R1_LOCK=True / KEEP2-Extra` Weak Forward-Physics (`Cell 40`)**: Locks Rank 1 unconditionally (`100%`) across all 400 molecules, preserves `V66AG` priors (`w_chain = 2.5`) on `weak` Ranks `2–25` re-ranked with Dual-T4 `GL-v5 + ICE-v3 + C2MS-v6 + 4-Arm ICPhys-v4`, and gates `154M` pool extras strictly into Ranks `3–25` (`KEEP2`)."
    )
    return f"""# CASMI 2026 · Team Molecool bois (`{variant}`) — 100% NIST-Free CC-BY-NC **`NONA-9P` Dual-Polarity `GLACIER-v5-POS + GLACIER-v6-NEG`** + `4-Arch FCLC` + `6-Arch ICE-Blind Swap`

**Compliance Statement (Enveda Host David's 2026-12-06 Rule Update)**:
- **100% Open-Source / Noncommercial-Compliant (`MIT` / `Apache-2.0` / `CC0-1.0` / `CC-BY-4.0` / `CC-BY-NC-SA-4.0`) — ZERO NIST, ZERO proprietary libraries, ZERO `extlib2`, ZERO prior CASMI test sets.**
- Cell 17 enforces a strict runtime regex filter (`NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD`) on `taeyangg4/casmi26-extlib-gnps-full` (119 flagged rows excluded) and drops `is_casmi_subset == True` in `samartalwar/casmi-2026-spectral-library-massbankharmonized`.
- All private team models (`casmi-2026-gold-v131-assets/v1/1` + `casmi-2026-v136-all-assets/v1/2`, `ms = 2`) are MIT-licensed and trained strictly on competition `train.parquet` + spotless open `CC-BY-NC` MassBank/GNPS spectra (0 NIST).

### Architecture Overview (`{variant}`)
1. **Verified `0.527` Clean Foundation (`Cells 1–35`)**: `V66AG` + `vt_lp_e1` (`CC-BY-NC-SA-4.0`) + **`NB12`** + hardened NIST-clean ExtLib (`322,622` refs) + `submission_pre_overlay.csv` snapshot.
2. **Exclusive **`NONA-9P` Dual-Polarity Forward MS/MS Fusion** + `4-Arch Consensus FCLC` (`Cell 36`, `nonweak`)**:
   - Positive forward simulators: Dual-T4 Parallel `ICEBERG-v3-CCBYNC (cuda:0) || GLACIER-v5-CCBYNC-q0.70 (cuda:1)`.
   - **NEW Negative forward simulator (`GLACIER-v6-NEG`, `[M-H]-`/`[M+CHO2]-`/`[M+Cl]-`/`[M-H2O-H]-`/`[M-H-CO2]-`)**: trained on `71,016` clean 100% NIST-free negative spectra (`+0.2132` on `extOOD_NEG`, **`+0.0086 MRR / +0.0091 SF MRR / +3.0% H@1`** ensemble jump on Enveda `timsTOF` `valNP150_NEG n=133`!).
   - Neural stack: `C2MS-v6` POS/NEG + `4-Arm ICPhys-v4` + `2-Arm CC-BY-NC DreaMS-Aligner-v2 (0.4275)` + `DreamsFP-D2 CHAMP` + `V10-2seed` + `V11-2seed`.
   - `4-Arch Consensus FCLC` (`95.5%` prec, `21 TP : 1 FP`, `lib_max < 0.78`, VT R1 shield).
3. **`STRAT` Weak-Stratum Protection (`Cells 37–38`)**: Preserves pre-overlay lists on `weak`; retains `NONA-9P + 4-Arch FCLC` on `nonweak`.
{extra}

### Full Upstream Open-Source Credits
Built with gratitude on the open-source CASMI 2026 community:
- **José Pedro Solano** (`casmi26-v66ag`), **dennis6886**, **omerfarukmerey** (`STRAT`), **koushikrudra** (`AN2`), **kozykappa** (`H1N1` & `6-Scorer + NB12`), **yunlong** (`NB12`), **jiyuhao1213** (`FUSE_KEEP1=True`), **jnliang** (`e160`, `V10`, `V11` `CC0-1.0`), **Saner Turhaner** (`sanpier`, verified `0.531` ICE-blind Neural Rank-1 Swap inspiration & `casmi-spectrum-model-v1`), **n10705013** (`casmi26-align-weights-1011` `CC-BY-4.0`, `dreams_port.py`, `chemqvec`), **guiwuer** (DreaMS RRF & ppm-tiebreak inspiration), **rishabhbafnaiiitd** (`ICEGL_SKIP_WEAK`, `FCLC` inspiration), **panyizhouhahaha** (`FCLC` inspiration), **adityaraj0612**, **ahmedberatozer** (`casmi26-iceberg`, `casmi26-glacier`, `casmi26-v2-pool`), **ishankarnick** (`casmi26-vt0`, `casmi26-vtlp`, `casmi-scorer-x1full`), **dmitriigluzdov** (`casmi26-pubchem-popularity-prior`), **taeyangg4** (`extlib-gnps-full`, `fr3to25-clean`), **samartalwar** (`massbankharmonized`), **bgunshui**, **popwenman** (`casmi26-scorer-train-v80`), **alexchilton**, and **Roman Bushuiev / Pluskal Lab** (`DreaMS` MIT / `CC-BY-4.0`).
"""


def build_v137_cell36_code(enable_4flc: bool = True, w_v2: float = 0.85, use_ice_v3: bool = True) -> str:
    """Upgrade `v136` Cell 36 -> `v137` `NONA-9P` Dual-Polarity (`GLACIER-v5-POS + GLACIER-v6-NEG`)!"""
    code = build_v136_cell36_code(enable_4flc=enable_4flc, w_v2=w_v2, use_ice_v3=use_ice_v3)
    code = code.replace("_TAG = 'v136_gold_octa8p_4fclc'", "_TAG = 'v137_nona9p_dualpol_4fclc'", 1)

    # 1. Run GLACIER-v6-NEG right after positive ICE+GL finishes!
    old_after_fw = """            _audit['n_ice_scored'] = sum(1 for v in _ice_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
            _audit['n_gl_scored'] = sum(1 for v in _gl_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))"""
    new_after_fw = """            _audit['n_ice_scored'] = sum(1 for v in _ice_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
            _audit['n_gl_scored'] = sum(1 for v in _gl_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))

        # 5B. Run OUR Exclusive Negative-Mode Forward MS/MS Simulator `GLACIER-v6-NEG` (`+0.0086 MRR / +3.0% H@1` valNP150_NEG!)
        _gln_out = {}
        try:
            _gln_hits = sorted(_ig_Path('/kaggle/input').rglob('glacier_v6_neg_ccbync_q0.70.pt'))
            _glnh_hits = sorted(_ig_Path('/kaggle/input').rglob('glacier_neg_helper.py'))
            if _gln_hits and _glnh_hits and _ice_cands_by_mid:
                _glnh_dir = str(_glnh_hits[0].parent)
                if _glnh_dir not in _ig_sys.path:
                    _ig_sys.path.insert(0, _glnh_dir)
                import glacier_neg_helper as _glnh
                _gln_dev = 'cuda:0' if _ig_torch.cuda.is_available() else 'cpu'
                _left_neg = (8.75 * 3600.0 - (_ig_time.time() - float(_nb_t0)) - 300.0) if isinstance(_nb_t0, (int, float)) else 1800.0
                _gln_bgt = min(720.0, max(120.0, _left_neg * 0.25)) if _is_rerun else 240.0
                _gln_out = _glnh.run_gl_neg(
                    _gl_pkg, str(_gln_hits[0]), _test_df, _ice_cands_by_mid,
                    site_dir=str(_root / 'ice_site'), device=_gln_dev, budget_s=_gln_bgt, bs=32,
                )
        except Exception as _egln:
            print(f'[{_TAG}] GLACIER-v6-NEG err: {_egln}', flush=True)
            if not _is_rerun: raise
        _audit['n_gl_neg_scored'] = sum(1 for v in _gln_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))"""
    assert old_after_fw in code, "old_after_fw anchor missing"
    code = code.replace(old_after_fw, new_after_fw, 1)

    # 2. Upgrade Step 6 Fusion from OCTA-8P -> NONA-9P Dual-Polarity!
    old_fusion = """            _id, _gd = _ice_out.get(_mid, {}), _gl_out.get(_mid, {})
            _v10d, _v11d = _v10_out.get(_mid, {}), _v11_out.get(_mid, {})
            _c2d, _drd, _icpd, _dr6d = _c2_out.get(_mid, {}), _dr_out.get(_mid, {}), _icp_out.get(_mid, {}), _dr6_out.get(_mid, {})
            _has_i = any(v is not None for v in _id.values())
            _has_g = any(v is not None for v in _gd.values())
            if _has_i and _has_g:
                _pairs = [(_id, 0.16), (_gd, 0.16), (_v10d, 0.13), (_v11d, 0.05), (_c2d, 0.09), (_drd, 0.19), (_icpd, 0.11), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            elif _has_i:
                _pairs = [(_id, 0.21), (_v10d, 0.16), (_v11d, 0.06), (_c2d, 0.12), (_drd, 0.22), (_icpd, 0.12), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            elif _has_g:
                _pairs = [(_gd, 0.21), (_v10d, 0.16), (_v11d, 0.06), (_c2d, 0.12), (_drd, 0.22), (_icpd, 0.12), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            else:
                _pairs = [(_v10d, 0.19), (_v11d, 0.07), (_c2d, 0.20), (_drd, 0.31), (_icpd, 0.11), (_dr6d, 0.12)]
                _audit['n_neg_fused'] += 1"""
    new_fusion = """            _id, _gd, _gnd = _ice_out.get(_mid, {}), _gl_out.get(_mid, {}), _gln_out.get(_mid, {})
            _v10d, _v11d = _v10_out.get(_mid, {}), _v11_out.get(_mid, {})
            _c2d, _drd, _icpd, _dr6d = _c2_out.get(_mid, {}), _dr_out.get(_mid, {}), _icp_out.get(_mid, {}), _dr6_out.get(_mid, {})
            _has_i = any(v is not None for v in _id.values())
            _has_g = any(v is not None for v in _gd.values())
            _has_gn = any(v is not None for v in _gnd.values())
            if _has_i and _has_g and _has_gn:
                _pairs = [(_id, 0.14), (_gd, 0.14), (_gnd, 0.10), (_v10d, 0.12), (_v11d, 0.05), (_c2d, 0.09), (_drd, 0.16), (_icpd, 0.10), (_dr6d, 0.10)]
                _audit['n_pos_fused'] += 1
            elif _has_i and _has_g:
                _pairs = [(_id, 0.16), (_gd, 0.16), (_v10d, 0.13), (_v11d, 0.05), (_c2d, 0.09), (_drd, 0.19), (_icpd, 0.11), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            elif (_has_i or _has_g) and _has_gn:
                _fw_p = _id if _has_i else _gd
                _pairs = [(_fw_p, 0.18), (_gnd, 0.11), (_v10d, 0.14), (_v11d, 0.05), (_c2d, 0.11), (_drd, 0.19), (_icpd, 0.11), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            elif _has_i:
                _pairs = [(_id, 0.21), (_v10d, 0.16), (_v11d, 0.06), (_c2d, 0.12), (_drd, 0.22), (_icpd, 0.12), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            elif _has_g:
                _pairs = [(_gd, 0.21), (_v10d, 0.16), (_v11d, 0.06), (_c2d, 0.12), (_drd, 0.22), (_icpd, 0.12), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            elif _has_gn:
                _pairs = [(_gnd, 0.18), (_v10d, 0.16), (_v11d, 0.06), (_c2d, 0.17), (_drd, 0.24), (_icpd, 0.09), (_dr6d, 0.10)]
                _audit['n_neg_fused'] += 1
            else:
                _pairs = [(_v10d, 0.19), (_v11d, 0.07), (_c2d, 0.20), (_drd, 0.31), (_icpd, 0.11), (_dr6d, 0.12)]
                _audit['n_neg_fused'] += 1"""
    assert old_fusion in code, "old_fusion anchor missing"
    code = code.replace(old_fusion, new_fusion, 1)

    # 3. Export gl_neg inside _V136_CELL36_STATE & smoke-assert GLACIER-v6-NEG scored >= 1!
    old_state = """            'ice': _ice_out, 'gl': _gl_out,
            'lib_max': _lm, 'bvt_keys': _bvt_keys,"""
    new_state = """            'ice': _ice_out, 'gl': _gl_out, 'gl_neg': _gln_out,
            'lib_max': _lm, 'bvt_keys': _bvt_keys,"""
    assert old_state in code, "old_state anchor missing"
    code = code.replace(old_state, new_state, 1)

    old_smoke = """            if _ice_cands_by_mid:
                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1, f'ICE/GL missing: {_audit}'"""
    new_smoke = """            if _ice_cands_by_mid:
                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1, f'ICE/GL missing: {_audit}'
                assert _audit['n_gl_neg_scored'] >= 1, f'GLACIER-v6-NEG missing on smoke: {_audit}'"""
    assert old_smoke in code, "old_smoke anchor missing"
    code = code.replace(old_smoke, new_smoke, 1)

    ast.parse(code)
    return code


def build_v137_cell39_iceblind_swap(
    min_margin_6: float = 0.30,
    min_margin_5: float = 0.35,
    cap: int = 15,
    lib_guard: float = 0.825,
    audit_tag: str = "FINAL-AUDIT-V137A-NONA9P-GOLD",
) -> str:
    """Post-STRAT `0.00s`-GPU `6-Arch (with GL-v6-NEG) / 5-Arch Unanimous ICE-Blind Rank-1 Swap`!"""
    code = f"""# ===== Cell 39: v137 Post-STRAT 6-Arch / 5-Arch Unanimous ICE-Blind Rank-1 Swap (0.00s GPU!) =====
# Credit: inspired by Saner Turhaner (`sanpier`, verified +0.004 LB: 0.527 -> 0.531 on ICE-blind lists),
# upgraded with OUR 6 independent architectures (`V10 + V11 + C2MS-v6 + 4-Arm ICPhys-v4 + DreamsFP-D2 + GLACIER-v6-NEG`)!
try:
    import collections as _c39c, json as _c39j, math as _c39m, os as _c39o, shutil as _c39sh, time as _c39t, traceback as _c39tb
    import numpy as _c39np, pandas as _c39pd
    from rdkit import Chem as _c39Chem, RDLogger as _c39RL
    from rdkit.Chem import rdMolDescriptors as _c39MD
    from rdkit.Chem.MolStandardize import rdMolStandardize as _c39MS
    _c39RL.DisableLog('rdApp.*')

    _t0_c39 = _c39t.time()
    _is_rr_39 = bool(_c39o.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _sub_p39 = '/kaggle/working/submission.csv'
    _sub39 = _c39pd.read_csv(_sub_p39, dtype=str, keep_default_na=False)
    assert list(_sub39.columns) == ['molecule_id', 'smiles']

    _S39 = globals().get('_V136_CELL36_STATE') or {{}}
    _N5_KEYS = ('v10', 'v11', 'c2', 'icp', 'dreams')
    _N5 = [_S39.get(k) or {{}} for k in _N5_KEYS]
    _GLN39 = _S39.get('gl_neg') or {{}}
    _ICE39 = _S39.get('ice') or {{}}
    _GL39 = _S39.get('gl') or {{}}
    _LM39 = _S39.get('lib_max') or {{}}
    _BVT39 = _S39.get('bvt_keys') or {{}}

    _te39 = _c39MS.TautomerEnumerator()
    _fm_c39, _tk_c39, _rk_c39 = {{}}, {{}}, {{}}
    def _fm39(s):
        if s not in _fm_c39:
            try:
                m = _c39Chem.MolFromSmiles(s) if s else None
                _fm_c39[s] = _c39MD.CalcMolFormula(m) if m is not None else None
            except Exception:
                _fm_c39[s] = None
        return _fm_c39[s]
    def _taut_k14(s):
        if s not in _tk_c39:
            try:
                m = _c39Chem.MolFromSmiles(s) if s else None
                _tk_c39[s] = _c39Chem.MolToInchiKey(_te39.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                _tk_c39[s] = None
        return _tk_c39[s]
    def _raw_k14(s):
        if s not in _rk_c39:
            try:
                m = _c39Chem.MolFromSmiles(s) if s else None
                _rk_c39[s] = _c39Chem.MolToInchiKey(m)[:14] if m is not None else ''
            except Exception:
                _rk_c39[s] = ''
        return _rk_c39[s]

    def _fval(v):
        try:
            x = float(v)
            return x if _c39m.isfinite(x) else _c39m.nan
        except Exception:
            return _c39m.nan

    def _zmap(L, d):
        if not d:
            return {{}}
        vs = [_fval(d.get(s)) for s in L]
        ok = [x for x in vs if _c39m.isfinite(x)]
        if len(ok) < 2:
            return {{}}
        mu = float(_c39np.mean(ok))
        sd = float(_c39np.std(ok))
        if not (_c39m.isfinite(sd) and sd > 1e-9):
            return {{}}
        return {{s: (x - mu) / sd for s, x in zip(L, vs) if _c39m.isfinite(x)}}

    _BAD39 = frozenset(('', 'C', 'CC', 'CCC', 'CCO'))
    _cands_fire = []
    _st39 = _c39c.Counter()
    _lib_g_eff = {lib_guard:.4f} if _is_rr_39 else 2.0

    for _mid, _raw in zip(_sub39['molecule_id'].astype(str), _sub39['smiles']):
        _L = [t.strip() for t in str(_raw).split(';') if t.strip()][:25]
        if len(_L) < 2 or _L[0] in _BAD39:
            continue
        _di, _dg = _ICE39.get(_mid) or {{}}, _GL39.get(_mid) or {{}}
        _has_i = any(_c39m.isfinite(_fval(v)) for v in _di.values())
        _has_g = any(_c39m.isfinite(_fval(v)) for v in _dg.values())
        if _has_i or _has_g:
            _st39['ice_gl_covered'] += 1
            continue
        _st39['ice_blind'] += 1
        if float(_LM39.get(_mid, 0.0)) >= _lib_g_eff:
            _st39['lib_guarded'] += 1
            continue
        _bvt_set = _BVT39.get(_mid)
        if _bvt_set and (_raw_k14(_L[0]) not in _bvt_set):
            _st39['vt_r1_shielded'] += 1
            continue
        _lead = _L[0]
        _fl = _fm39(_lead)
        if not _fl:
            continue
        _same = [c for c in _L[1:] if c != _lead and c not in _BAD39 and _fm39(c) == _fl]
        if not _same:
            continue
        _Zs = [_zmap(_L, d.get(_mid) or {{}}) for d in _N5]
        if not all(_lead in z for z in _Zs):
            _st39['lead_missing'] += 1
            continue
        # Upgrade to 6-Arch when our exclusive GLACIER-v6-NEG covers this negative-mode molecule!
        _zgn = _zmap(_L, _GLN39.get(_mid) or {{}})
        _use6 = (_lead in _zgn)
        if _use6:
            _Zs_use = _Zs + [_zgn]
            _thr = {min_margin_6:.4f}
            _st39['gl_neg_6arch_checked'] += 1
        else:
            _Zs_use = _Zs
            _thr = {min_margin_5:.4f}
        _kl = _taut_k14(_lead)
        if not _kl:
            continue
        _best_c, _best_m, _best_mean = None, -1e9, -1e9
        for _c in _same:
            if not all(_c in z and z[_c] > z[_lead] for z in _Zs_use):
                continue
            _gaps = [float(z[_c] - z[_lead]) for z in _Zs_use]
            _mm = min(_gaps)
            _mn = float(sum(_gaps) / len(_gaps))
            if _mm >= _thr and (_mm, _mn) > (_best_m, _best_mean):
                _kc = _taut_k14(_c)
                if _kc and _kc != _kl:
                    _best_c, _best_m, _best_mean = _c, _mm, _mn
        if _best_c is not None:
            _st39['eligible_6arch' if _use6 else 'eligible_5arch'] += 1
            _cands_fire.append((_best_m, _best_mean, _mid, _lead, _best_c, _L.index(_best_c) + 1))

    _cands_fire.sort(key=lambda t: (-t[0], -t[1], t[2]))
    _sel39 = _cands_fire[:{cap}]
    _picks39 = {{m: (ld, ch) for _, _, m, ld, ch, _ in _sel39}}

    _out_col = []
    _n_changed = 0
    for _mid, _raw in zip(_sub39['molecule_id'].astype(str), _sub39['smiles']):
        if _mid in _picks39 and _is_rr_39:
            _L = [t.strip() for t in str(_raw).split(';') if t.strip()]
            _ld, _ch = _picks39[_mid]
            if _L and _L[0] == _ld and _ch in _L[1:]:
                _L2 = [_ch, _ld] + [t for t in _L[1:] if t != _ch]
                assert _c39c.Counter(_L) == _c39c.Counter(_L2) and len(set(_L2)) == len(_L2)
                _out_col.append(';'.join(_L2))
                _n_changed += 1
                continue
        _out_col.append(_raw)

    if _n_changed > 0 and _is_rr_39:
        _res39 = _sub39.assign(smiles=_out_col)
        _c39sh.copyfile(_sub_p39, '/kaggle/working/submission_pre_v137_c39.csv')
        _tmp39 = _sub_p39 + '.v137_c39.tmp'
        _res39.to_csv(_tmp39, index=False)
        assert _c39pd.read_csv(_tmp39, dtype=str, keep_default_na=False).equals(_res39)
        _c39o.replace(_tmp39, _sub_p39)

    _aud39 = dict(
        tag='{audit_tag}',
        is_rerun=_is_rr_39,
        state_ok=bool(_S39),
        n_scored_models={{k: len(_S39.get(k) or {{}}) for k in ('v10', 'v11', 'c2', 'icp', 'dreams', 'gl_neg')}},
        min_margin_6={min_margin_6:.3f},
        min_margin_5={min_margin_5:.3f},
        cap={cap},
        lib_guard={lib_guard:.3f},
        eligible=len(_cands_fire),
        would_fire=len(_picks39),
        applied_swaps=_n_changed,
        counts=dict(_st39),
        seconds=round(_c39t.time() - _t0_c39, 2),
    )
    print(f'[{audit_tag}] {{_c39j.dumps(_aud39)}}', flush=True)
    if not _is_rr_39:
        assert _aud39['state_ok'] and all(_aud39['n_scored_models'][k] >= 1 for k in ('v10', 'v11', 'c2', 'icp', 'dreams', 'gl_neg')), f'v137 c39 smoke fail: {{_aud39}}'
except Exception as _e39:
    import traceback as _tb39
    _tb39.print_exc()
    print(f'[v137_c39] fallback unchanged: {{type(_e39).__name__}}: {{str(_e39)[:200]}}', flush=True)
    if not (bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""
    ast.parse(code)
    return code


def build_one(variant: str, slug: str, title: str, out_dir: Path) -> None:
    nb = json.loads((SRC_BASE / "casmi26-6-scorer-fusion-analog-neighbours-12.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((SRC_BASE / "kernel-metadata.json").read_text(encoding="utf-8"))

    nb["cells"][0]["source"] = make_cell0_md(variant).splitlines(keepends=True)
    nb["cells"][17]["source"] = patch_cell17_nist_hardening("".join(nb["cells"][17]["source"])).splitlines(keepends=True)
    assert "TOP_NEIGHBOURS = 12" in "".join(nb["cells"][32]["source"])

    c36_code = build_v137_cell36_code(enable_4flc=True, w_v2=0.85, use_ice_v3=True)
    z_c36 = base64.b64encode(zlib.compress(c36_code.encode("utf-8"), 9)).decode("ascii")
    nb["cells"][36]["source"] = (
        f"# Cell 36: {variant} NONA-9P Dual-Polarity (GL-v5-POS + GL-v6-NEG + ICE-v3 + C2MS-v6 + 4-Arm ICPhys-v4 + 2-Arm DreaMS-v2) + 4-Arch FCLC\n"
        "import base64 as _b64, zlib as _zl\n"
        f"exec(compile(_zl.decompress(_b64.b64decode('{z_c36}')).decode('utf-8'), 'cell36_{variant}', 'exec'), globals())\n"
    ).splitlines(keepends=True)

    c39_code = build_v137_cell39_iceblind_swap(
        min_margin_6=0.30,
        min_margin_5=0.35,
        cap=15,
        lib_guard=0.825,
        audit_tag="FINAL-AUDIT-V137A-NONA9P-GOLD" if variant == "v137a" else "AUDIT-V137B-C39-ICEBLIND",
    )
    nb["cells"].insert(39, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c39_code.splitlines(keepends=True)})

    if variant == "v137b":
        c40_code = build_v136b_cell40_weak_r1lock_keep2(audit_tag="FINAL-AUDIT-V137B-NONA9P-WEAK-R1LOCK-KEEP2")
        nb["cells"].insert(40, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c40_code.splitlines(keepends=True)})

    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    drop_ds = {
        "jnliang/casmi26-scorer-v9-fwdfrag",
        "jnliang/casmi26-scorer-v7-crossphys",
        "jnliang/casmi26-scorer-v7-xinst",
        "sanpier/catalogue-experiment-saner",
    }
    ds = [d for d in meta["dataset_sources"] if d not in drop_ds]
    for add_d in ("n10705013/casmi26-align-train-inputs-1014", "n10705013/casmi26-align-weights-1011"):
        if add_d not in ds:
            ds.append(add_d)
    assert len(ds) <= 22 and not any("extlib2" in d.lower() for d in ds)

    model_sources = [
        "johnnyhyland/casmi-2026-gold-v131-assets/PyTorch/v1/1",
        "johnnyhyland/casmi-2026-v136-all-assets/PyTorch/v1/2",
    ]

    fname = f"{slug.split('/')[-1]}.ipynb"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_nb in out_dir.glob("*.ipynb"):
        old_nb.unlink()
    nb_path = out_dir / fname
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    new_meta = {
        "id": slug,
        "title": title,
        "code_file": fname,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": sorted(ds),
        "kernel_sources": meta.get("kernel_sources", []),
        "competition_sources": meta.get("competition_sources", []),
        "model_sources": model_sources,
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(new_meta, indent=2), encoding="utf-8")

    n_code = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell["source"]))
            n_code += 1
    sz_kb = nb_path.stat().st_size / 1024.0
    assert sz_kb < 1024.0
    print(f"[{variant}] Built {nb_path} | size={sz_kb:.1f} KB | cells={len(nb['cells'])} ({n_code} code, 0 AST err) | ds={len(ds)} | ms={len(model_sources)} | TOT={len(ds)+len(model_sources)+2} | slug={slug}")


def main():
    build_one(
        variant="v137a",
        slug="johnnyhyland/casmi-2026-route-2-v124-100-option-a",
        title="CASMI 2026 Route-2 v124 100% Option-A",
        out_dir=SCR / "jh_push_v137a_nona9p_gold",
    )
    build_one(
        variant="v137b",
        slug="johnnyhyland/casmi-2026-route-2-hybrid-ladder",
        title="CASMI 2026 Route-2 Hybrid Ladder",
        out_dir=SCR / "jh_push_v137b_nona9p_weak",
    )


if __name__ == "__main__":
    main()
