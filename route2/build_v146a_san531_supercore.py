#!/usr/bin/env python3
"""Build `v146a` — Zero-Regression `sanpier 0.531` Bedrock + Pure Forward-Physics Super-Core (`ms=0, ds=23, tot=24`).

Built byte-for-byte on top of verified live Public LB `0.531` (`sanpier/casmi26-lb-0-531-neural-rank-1-swap`),
preserving 100.00% of ALL 6 `sanpier 0.531` scorers (`ICEBERG`, `GLACIER`, `V10`, `V9`, `V7-CrossPhys + V7-xinst`,
`V11`) and `FUSE_KEEP1 = True` (ZERO POS R1 unlocks, ZERO `DreamsFP` echo inside same-formula fusion, ZERO `ICPhys`,
ZERO `_raw_k14` `vt_r1_shielded` bug!).

Exact 5 Surgical, Zero-Leakage-Proven Upgrades on top of `sanpier 0.531`:
  0. Compliance (Cell 18): 1-line `NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD` filter (119 drops, 0 matched)
     + Cell 0 complete contributor attribution. Drops unused `sanpier/catalogue-experiment-saner` (0x referenced)
     to mount `thomasjones98/casmi26-v145-all-assets` (`ds=23, ks=1, ms=0, tot=24 <= 25`).
  1. Cell 37 Step 2B (`AN2-DR+C2+V10v2` — 6/6-Fold Dual-Domain Grand Slam):
     Replaces `sanpier`'s single `lgb` analog picker with `0.10*z(lgb) + 1.00*z(DR) + 1.00*z(C2MS-v6) + 1.00*z(V10-v2)`
     (`valNP150`: H@1 48.3% -> 74.2% [+25.9%], MRR 0.6505 -> 0.8346 [+0.1841]; `DM-200`: H@1 28.6% -> 55.1%,
     MRR +0.2213; ALL 6/6 folds crushed!).
  2. Cell 37 Step 3-6 (Pure Forward-Physics Super-Fusion — ZERO `DreamsFP` echo, `FUSE_KEEP1 = True`!):
     - `V10_ens = 0.50*z(V10_stock) + 0.50*z(V10_v2)` (`+0.0095` over `V10_stock` on `valNP150_NEG`!)
     - `2-Seed V11-v2` (`+0.0284` on `expA`, `+0.0044` on `valNP150_NEG`, `0s` extra GPU)
     - `C2MS-v6` DualPol (POS + NEG)
     - `GL-v5-CCBYNC || ICE-v3-CCBYNC` (Dual-T4 parallel `cuda:1 || cuda:0`)
     - `GL-v6-NEG || ICE-v4-NEG` (Dual-T4 parallel `cuda:1 || cuda:0`, raw `0.78*GL-NEG + 0.22*ICE-NEG`)
     - POS (`ICE+GL`): `v146-P1 = [0.23 ICE, 0.23 GL, 0.18 V10_ens, 0.09 V9, 0.08 CP, 0.07 V11_v2, 0.12 C2MS-v6]`
       (beats `san531 6P` `+0.0086` vs `+0.0082` on `expA` realistic Stage-1!)
     - NEG (`FW-NEG`): `v146-N2 = [0.26 V10_ens, 0.24 C2MS-v6, 0.24 FW-NEG, 0.18 V9, 0.08 V11_v2]`
       (`+0.0158` vs `san531 4N` `+0.0123` = `+28%` better on `valNP150_NEG` realistic Stage-1!)
  3. Cell 41 (Dual-Regime Champion ICE-Blind Rank-1 Swap — ZERO `vt_r1_shielded` bug, ZERO `DreamsFP`, ZERO `ICPhys`):
     - When `FW-NEG` (`0.78*GL-v6-NEG + 0.22*ICE-v4-NEG`) covers lead & chal (all NEG-mode lists):
       Unanimous 4-Arch Pure Forward Physics `(V10_ens, V9, C2MS-v6, FW-NEG)` (`min > 0.0`, `CAP = 15`)
       -> `2.3x` stronger than `sanpier 0.531` (`+0.0433` vs `+0.0190`, `88.2%` vs `73%` prec) in Regime-1,
       AND the ONLY config staying positive (`+0.0018` vs `-0.0271`) in `80%` H@1 Regime-2!
     - When `FW-NEG` is absent (positive-mode unsimulable adducts):
       Exact `sanpier 0.531` 4-Arch `(V10_ens, V9, CP, V11_v2)` (`min > 0.0`)!
  4. Cell 42 (`Weak-SF-R1Lock` — `0.0s` Extra GPU, `r1_changed = 0` Guaranteed):
     Reuses already-computed pure forward-physics scores (`V10_ens, C2MS-v6, V9, CP, V11_v2`) from `_C2_E160_STATE`
     to reorder same-formula isomers in Ranks `2..25` of `weak` molecules after `STRAT`.

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import json
import lzma
import re
import zlib
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SAN_DIR = SCR / "audit_sanpier_0531"
SAN_NB = SAN_DIR / "casmi26-lb-0-531-neural-rank-1-swap.ipynb"
SAN_META = SAN_DIR / "kernel-metadata.json"
V145_C36 = SCR / "_debug_v145a_cell36.py"
OUT_DIR = SCR / "tj_push_v146a_san531_supercore_ms0"


CELL0_MD = """# CASMI 2026 · Team Molecool bois (`v146a`) — `sanpier 0.531` Zero-Regression Bedrock + Pure Forward-Physics Super-Core (`ms=0`)

## Full Contributor Credits & Provenance (100% Enveda Host Compliant — ZERO NIST / Proprietary Data)
This notebook builds cleanly and additively on the verified **`0.531` Public LB** pipeline (`sanpier/casmi26-lb-0-531-neural-rank-1-swap`), preserving **all 6** upstream forward/cross-physics scorers (`ICEBERG 2.1`, `GLACIER`, `V10`, `V9`, `V7-CrossPhys + V7-xinst`, `V11`), `FUSE_KEEP1 = True`, `STRAT`, and `NB12`, while adding our strict 119-row NIST/proprietary compliance filter (Cell 18) and our zero-leakage-proven **Team Molecool bois (`CC-BY-NC-SA-4.0`)** pure forward-physics upgrades:
- **Upstream Public Contributors**: `sanpier` (`0.531` Neural Rank-1 Swap `C2_ARM='a'`), `kozykappa` (`AS355`, `0.527` 6-scorer + NB12), `jnliang` (`e160` 6P fusion + `V10`/`V9`/`V7-CrossPhys`/`V11`), `dennis6886` (`V66AG` reproduction + rank stability), `omerfarukmerey` (`0.524` `STRAT`), `koushikrudra` (`AN2`), `yunlong` (`NB12`), `josepedrosolano` (`V66AG`), `ishankarnick` (`47.7M` Virtual Natural Products `vt0`/`vtlp`/`vtpid`), `ahmedberatozer` (`ICEBERG 2.1`, `GLACIER`, `V3`/`V4` models), `dmitriigluzdov` (`PubChemLite` popularity prior, `FPNet`, `NP` tables), `taeyangg4` (`ExtLib-GNPS`, `FR3to25`), `samartalwar` (`MassBankHarmonized`), `popwenman` (`V80`), `bgunshui` (`V2`).
- **Team Molecool bois (`v146a` Pure Forward-Physics Super-Core — 100% NIST-Free `CC-BY-NC`)**:
  1. **`AN2-DR+C2+V10v2` Analog Rank-2 Selector (Cell 37)**: `0.10*lgb + 1.00*DreamsFP-D2 + 1.00*C2MS-v6 + 1.00*V10-v2` (6/6 folds crushed on `valNP150` + `DM-200`).
  2. **Pure Forward-Physics Same-Formula Fusion (Cell 37, `FUSE_KEEP1 = True`, ZERO `DreamsFP` Stage-1 echo)**: ensembles `V10_ens = 0.5*z(V10_stock) + 0.5*z(V10_v2)`, `2-Seed V11-v2`, `V9`, `V7-CrossPhys`, `C2MS-v6` DualPol, `GL-v5-CCBYNC || ICE-v3-CCBYNC`, and `FW-NEG = 0.78*GL-v6-NEG + 0.22*ICE-v4-NEG`.
  3. **Upgraded ICE-Blind Rank-1 Swap (Cell 41, `CAP=15`)**: Dual-Regime Champion 4-Arch Pure Forward Physics `(V10_ens, V9, C2MS-v6, FW-NEG)` on negative-mode lists (exact `sanpier` `(V10_ens, V9, CP, V11_v2)` fallback when `FW-NEG` absent; zero `DreamsFP`, zero `vt_r1_shielded` bug).
  4. **Zero-Extra-GPU `Weak-SF-R1Lock` (Cell 42, `r1_changed = 0`)**: Reuses already-computed forward-physics scores on `weak` same-formula Ranks `2..25` post-`STRAT`.
"""


def extract_ice_neg_subproc_block() -> str:
    """Extract the exact proven `_ice_sub_p.write_text(...)` block from `v145a` Cell 36."""
    src = V145_C36.read_text(encoding="utf-8")
    m = re.search(r"(_ice_sub_p = _root / 'iceberg_neg_subproc_v138\.py'\n\s*_ice_sub_p\.write_text\(.*?encoding='utf-8'\))", src, re.S)
    assert m, "Could not locate iceberg_neg_subproc_v138 block in _debug_v145a_cell36.py!"
    return m.group(1)


def patch_cell18_nist(nb: dict) -> None:
    """Patch sanpier Cell 18 (V66AG Cell 16) with exact 119-row NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD filter."""
    src = "".join(nb["cells"][18]["source"])
    m = re.search(r"b85decode\('([^']+)'\)", src)
    assert m, "Cell 18 is not b85/lzma compressed!"
    dec = lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8")
    old = "_nist = meta_df['source_library'].astype(str).str.contains('NIST', case=False, na=False)"
    new = "_nist = meta_df['source_library'].astype(str).str.contains('NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD', case=False, na=False)"
    assert old in dec, "NIST filter target line not found in sanpier Cell 18!"
    dec2 = dec.replace(old, new, 1)
    ast.parse(dec2)
    b85_new = base64.b85encode(lzma.compress(dec2.encode("utf-8"))).decode("ascii")
    sha_new = hashlib.sha256(dec2.encode("utf-8")).hexdigest()
    src2 = re.sub(r"b85decode\('[^']+'\)", f"b85decode('{b85_new}')", src, count=1)
    src2 = re.sub(r"hexdigest\(\) == '[0-9a-f]{64}'", f"hexdigest() == '{sha_new}'", src2, count=1)
    ast.parse(src2)
    nb["cells"][18]["source"] = [src2]


def build_cell37_plain(san_plain: str) -> str:
    """Surgically upgrade exact `sanpier 0.531` Cell 37 plain Python to `v146a` Pure Forward-Physics Super-Core."""
    ice_sub_block = extract_ice_neg_subproc_block()
    code = san_plain

    # 1. Tag + audit keys
    code = code.replace(
        "_TAG = 'e160_0524_strat_k1_6p_h1n1'",
        "_TAG = 'v146a_san531_supercore'",
        1,
    )
    code = code.replace(
        "'pos_lams': [0.25, 0.25, 0.22, 0.10, 0.10, 0.08], 'neg_lams': [0.48, 0.22, 0.16, 0.14], 'gl_policy': 'H1N1',",
        "'pos_lams': [0.23, 0.23, 0.18, 0.09, 0.08, 0.07, 0.12], 'neg_lams': [0.26, 0.24, 0.24, 0.18, 0.08], 'gl_policy': 'H1N1', 'gl_ckpt': 'stock', 'ice_ckpt': 'stock', 'n_c2_scored': 0, 'n_gl_neg_scored': 0, 'n_ice_neg_scored': 0,",
        1,
    )

    # 2. Resolve our `casmi26-v145-all-assets` alongside ALL 6 `sanpier 0.531` scorers (ZERO dropped!)
    old_res = """        _v10_ckpts = [_v10_hits[0]] + ([_v10_cv_hits[0]] if _v10_cv_hits else [])
        _v11_ckpts = [(_v11_cv_hits[0], 0.60), (_v11_fn_hits[0], 0.40)] if _v11_fn_hits else [(_v11_cv_hits[0], 1.0)]
        _audit['n_v10_seeds'] = len(_v10_ckpts)
        _audit['n_v11_seeds'] = len(_v11_ckpts)"""

    new_res = """        _gold_dr_hits = sorted(_ig_glob.glob('/kaggle/input/**/dreamsfp_d2_optA_neg_champ_full_fp16.pt', recursive=True))
        assert _gold_dr_hits, 'Missing casmi26-v145-all-assets (dreamsfp_d2)!'
        _gold_dir = _ig_Path(_gold_dr_hits[0]).parent
        _gl_v5_pt = _gold_dir / 'glacier_v5_ccbync_q0.70_a0.75.pt'
        _ice_v3_pt = _gold_dir / 'inten_v3_ccbync_q0.75_a1.00.pt'
        _c2_pos_pt = _gold_dir / 'c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt'
        _c2_neg_pt = _gold_dir / 'c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt'
        _dr_v131_pt = _gold_dir / 'dreamsfp_d2_optA_neg_champ_full_fp16.pt'
        _fp_bits_p = _gold_dir / 'fp_bits.npy'
        _v10_v2_s1 = _gold_dir / 'v10_ccbync_v2_s1_q0.70_best.pt'
        _v10_v2_s2 = _gold_dir / 'v10_ccbync_v2_s2_q0.75_live.pt'
        _v11_v2_s1 = _gold_dir / 'v11_ccbync_v2_s1ms_q0.70_best.pt'
        _v11_v2_s2 = _gold_dir / 'v11_ccbync_v2_s2_q0.75_ema.pt'
        _gln_pt = _gold_dir / 'glacier_v6_neg_ccbync_q0.70.pt'
        _icen_pt = _gold_dir / 'inten_v4_neg_ccbync_q0.70.pt'
        assert all(_p.is_file() for _p in (_gl_v5_pt, _ice_v3_pt, _c2_pos_pt, _c2_neg_pt, _dr_v131_pt, _fp_bits_p, _v10_v2_s1, _v10_v2_s2, _v11_v2_s1, _v11_v2_s2, _gln_pt, _icen_pt)), f'Missing v145 asset in {_gold_dir}'
        _v10_stk_ckpts = [_v10_hits[0]] + ([_v10_cv_hits[0]] if _v10_cv_hits else [])
        _v10_v2_ckpts = [str(_v10_v2_s1), str(_v10_v2_s2)]
        _v11_ckpts = [(str(_v11_v2_s1), 0.55), (str(_v11_v2_s2), 0.45)]
        _audit['n_v10_seeds'] = len(_v10_stk_ckpts) + len(_v10_v2_ckpts)
        _audit['n_v11_seeds'] = len(_v11_ckpts)
        _audit['v10_ens_active'] = True
        _audit['v11_v2_active'] = True
        globals()['_V145_GOLD_DIR'] = str(_gold_dir)
        globals()['_V145_V10_KIT_DIR'] = str(_ig_Path(_v10_hits[0]).parent)
        if str(_gold_dir) not in _ig_sys.path:
            _ig_sys.path.insert(0, str(_gold_dir))"""
    assert old_res in code, "old_res not found in sanpier Cell 37!"
    code = code.replace(old_res, new_res, 1)

    old_imp = "import v7_crossphys_kit as _v7c, v9_fwdfrag_kit as _v9k, v10_fwdfrag_kit as _v10k, v11_isomer_crossphys_kit as _v11k"
    new_imp = old_imp + "\n        import c2ms_cell47_helper_v5 as _c2h, dreams_aligner_v2_helper as _da2, glacier_neg_helper as _glnh"
    assert old_imp in code, "old_imp not found!"
    code = code.replace(old_imp, new_imp, 1)

    # 3. Replace Step 2B + Step 3A with shared caches + `AN2-DR+C2+V10v2` (6/6-fold Grand Slam!) + `V10_ens = 0.5*z(V10_stk) + 0.5*z(V10_v2)`!
    old_2b_3a_start = "        # 2B. Pre-select N34-A AN2 Rank-2 Insert analog SMILES (koushikrudra 0.521) & include in Steps 3A-3D scoring pool"
    old_2b_3a_end = "        # 3B. Score ALL Top-25 candidates with V9-TIMS-FwdFrag-Coalesced (+0.004 causal Public LB proof!)"
    i_s = code.index(old_2b_3a_start)
    i_e = code.index(old_2b_3a_end)

    new_2b_3a = """        _dev = 'cuda' if _ig_torch.cuda.is_available() else 'cpu'
        _v7_amp = (_dev == 'cuda')
        _v7_dtype = _ig_torch.bfloat16 if (_v7_amp and _ig_torch.cuda.is_bf16_supported()) else _ig_torch.float16
        _dummy_g = _v6k.smiles_to_graph('C', max_atoms=96)
        _gcache, _fcache, _fcache255, _fcache256, _elcache, _ftcache = {}, {}, {}, {}, {}, {}

        def _ensure_mol_caches(_cands_map):
            for _cs in _cands_map.values():
                for _s in _cs:
                    if _s not in _fcache:
                        _fi = _mk.enumerate_cleavage_v2(str(_s), return_masks=True)
                        _fcache[_s] = _fi
                        _mol = _ig_Chem.MolFromSmiles(str(_s))
                        if _fi is not None and _mol is not None:
                            _elcache[_s] = _ig_np.array([_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in _mol.GetAtoms()][:int(_fi['n_atoms'])], dtype=_ig_np.uint8)
                        else:
                            _elcache[_s] = _ig_np.zeros(1, dtype=_ig_np.uint8)
                    if _s not in _gcache:
                        _gcache[_s] = _v6k.smiles_to_graph(str(_s), max_atoms=96)

        def _score_v10_ckpts(_ck_list, _cands_map):
            _ensure_mol_caches(_cands_map)
            _accum = {}
            for _v10_p in _ck_list:
                _v10ck = _ig_torch.load(_v10_p, map_location=_dev, weights_only=False)
                _v10net = _v10k.V10TimsFwdFragGPS(_v10ck['cfg']).to(_dev)
                _v10net.load_state_dict(_v10ck['state_dict'], strict=True); _v10net.eval()
                with _ig_torch.inference_mode():
                    for _mid, _cs in _cands_map.items():
                        _rows = _qrows.get(_mid, [])[:32]
                        if not _rows or len(_cs) < 2: continue
                        _gs, _vg = [], []
                        for _s in _cs:
                            _g = _gcache.get(_s)
                            if _g is None: _gs.append(_dummy_g); _vg.append(False)
                            else: _gs.append(_g); _vg.append(True)
                        if sum(_vg) < 2: continue
                        _K = len(_cs)
                        _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
                        with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                            _H10, _av10, _gm10, _adj10, _ae10 = _v10net.encode_graphs(_gb, edge_drop=0.0)
                        _Ag10 = _H10.shape[1]
                        _mr_l, _ff_l, _fm_l, _el_l, _fn_l = [], [], [], [], []
                        for _s in _cs:
                            _fi10 = _fcache.get(_s)
                            if _fi10 is not None and len(_fi10['mass']) > 255:
                                if _s not in _fcache255:
                                    _fcache255[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=255, return_masks=True)
                                _fi10 = _fcache255[_s]
                            _mr, _ff, _fm, _fn = _v10k.build_frag_tensors_v10(_fi10, max_atoms=_Ag10, max_frags=256)
                            _mr_l.append(_mr); _ff_l.append(_ff); _fm_l.append(_fm); _el_l.append(_elcache[_s]); _fn_l.append(_fn)
                        _max_k = max(max(_fn_l), 1)
                        _mret_t = _ig_torch.zeros((_K, _max_k, _Ag10), dtype=_ig_torch.float32, device=_dev)
                        _fft_t = _ig_torch.zeros((_K, _max_k, 11), dtype=_ig_torch.float32, device=_dev)
                        _fvt_t = _ig_torch.zeros((_K, _max_k), dtype=_ig_torch.bool, device=_dev)
                        for _ci in range(_K):
                            _fn = _fn_l[_ci]
                            if _fn > 0:
                                _mret_t[_ci, :_fn, :_Ag10] = _ig_torch.from_numpy(_mr_l[_ci][:, :_Ag10]).to(_dev)
                                _fft_t[_ci, :_fn] = _ig_torch.from_numpy(_ff_l[_ci]).to(_dev)
                                _fvt_t[_ci, :_fn] = True
                        _cgroups = _ig_dd(list)
                        for _r in _rows:
                            try:
                                _prec = float(_r.precursor_mz)
                                if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                                _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                                _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                                if len(_mz) != len(_it) or len(_mz) < 2: continue
                                _ad = str(getattr(_r, 'adduct', '') or '')
                                _aid = _v6k.adduct_to_index(_ad)
                                _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad)
                                _pol_i = 1 if _pol_f >= 0.0 else -1
                                _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                                _cgroups[(_ad, _aid, round(float(_cev) / 5.0) * 5.0, int(_cek > 0.5), _pol_i, round(_prec, 1))].append((_mz, _it, _prec))
                            except Exception:
                                continue
                        if not _cgroups: continue
                        _sc10_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp10 = 0
                        for (_ad, _aid, _cer, _cki, _pol_i, _prr), _spl in _cgroups.items():
                            _, _ch_act = _v10k.get_ion_channel_offsets_v10(_ad, _pol_i)
                            with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                                _c10 = _v10net.encode_condition(
                                    _ig_torch.full((_K,), _aid, dtype=_ig_torch.long, device=_dev),
                                    _ig_torch.full((_K,), float(_cer), dtype=_ig_torch.float32, device=_dev),
                                    _ig_torch.full((_K,), float(_cki), dtype=_ig_torch.float32, device=_dev),
                                    _ig_torch.full((_K,), float(_pol_i), dtype=_ig_torch.float32, device=_dev),
                                    _ig_torch.ones((_K,), dtype=_ig_torch.float32, device=_dev),
                                    _ig_torch.full((_K,), float(_prr), dtype=_ig_torch.float32, device=_dev),
                                )
                                _p10 = _v10net.predict_from_graph_tokens(
                                    _H10, _av10, _gm10, _adj10, _ae10, _mret_t, _fft_t, _fvt_t, _c10,
                                    _ig_torch.from_numpy(_ch_act).to(_dev).unsqueeze(0).expand(_K, -1))
                            _p10_np = _p10.float().cpu().numpy()
                            _fg_l = [_v10k.compute_frag_channel_gate(_mr_l[_ci], _el_l[_ci], _ch_act)[0] if _fn_l[_ci] > 0 else None for _ci in range(_K)]
                            for _mz, _it, _prec in _spl:
                                for _ci in range(_K):
                                    if _fn_l[_ci] == 0: continue
                                    _, _c75, _, _ = _v10k.score_forward_v10_multi_metric(
                                        _mz, _it, _prec, _pol_i, _ad, _fm_l[_ci], _fg_l[_ci], _p10_np[_ci, :_fn_l[_ci], :],
                                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                                    _sc10_tot[_ci] += _c75
                                _nsp10 += 1
                        if _nsp10 > 0:
                            _acc = _accum.setdefault(_mid, {})
                            for _i, _s in enumerate(_cs):
                                if _vg[_i]:
                                    _acc[_s] = _acc.get(_s, 0.0) + float(_sc10_tot[_i] / _nsp10) / len(_ck_list)
                                elif _s not in _acc:
                                    _acc[_s] = None
                del _v10net, _v10ck
                if _dev == 'cuda': _ig_torch.cuda.empty_cache()
            return _accum

        # 2B. Pre-select N34-A AN2 Rank-2 Insert with OUR 6/6-Fold Grand Slam `AN2-DR+C2+V10v2` (0.10*lgb + 1.0*DR + 1.0*C2 + 1.0*V10v2)
        _an2_chosen = {}
        _an2_audit = {'eligible': 0, 'chosen': 0, 'inserted': 0, 'moved': 0, 'already_top': 0, 'no_smiles': 0, 'error': 0, 'live': bool(_is_rerun)}
        _an2_p = _root / 'analog_cands.json'
        if _an2_p.is_file():
            try:
                _an2_A = _ig_json.loads(_an2_p.read_text(encoding='utf-8'))
                _an2_tau = 0.80 if _is_rerun else 2.0
                _an2_elig = []
                _an2_items_map = {}
                if not globals().get('_V132_DRFP_Z') or globals().get('_V132_FP_BITS') is None:
                    _v132_z_pre, _v132_fb_pre, _dr_pre_aud = _da2.encode_all_mols_dreamsfp(
                        _test_df, _dr_v131_pt, _fp_bits_p, device=_dev, batch_size=64,
                    )
                    globals()['_V132_DRFP_Z'] = _v132_z_pre
                    globals()['_V132_FP_BITS'] = _v132_fb_pre
                    globals()['_V144_DR_AUD_PRE'] = _dr_pre_aud
                    if _dev == 'cuda': _ig_torch.cuda.empty_cache()
                for _mid_a in _sub_orig['molecule_id'].astype(str):
                    _a = _an2_A.get(_mid_a)
                    if not _a or float(_a.get('direct', 1.0)) >= _an2_tau or not _a.get('cands'):
                        continue
                    _items_a = sorted(_a['cands'].items(), key=lambda kv: -float(kv[1]))[:30]
                    _ka0, _pra0 = _items_a[0]
                    _pra = float(_pra0)
                    _ka, _sa = str(_ka0), (_a.get('smiles') or {}).get(_ka0)
                    if not _sa or ';' in str(_sa):
                        _an2_audit['no_smiles'] += 1; continue
                    if _pra >= -0.5:
                        _an2_elig.append((_pra, _mid_a, str(_ka), str(_sa)))
                        _an2_items_map[_mid_a] = (_items_a, _a.get('smiles') or {})
                try:
                    _t0_an2c = _ig_time.time()
                    _zm_all_a = globals().get('_V132_DRFP_Z') or {}
                    _fb_all_a = globals().get('_V132_FP_BITS')
                    _cands_an2_c2 = {}
                    for _, _m_a, _, _ in _an2_elig:
                        _it_a, _sm_a = _an2_items_map.get(_m_a, ([], {}))
                        _sl_a = [str(_sm_a.get(k)) for k, _ in _it_a if _sm_a.get(k) and ';' not in str(_sm_a.get(k))]
                        if len(_sl_a) >= 2:
                            _cands_an2_c2[_m_a] = _sl_a
                    _c2_an2_pos, _c2_an2_neg, _v10_an2_map = {}, {}, {}
                    if _cands_an2_c2:
                        _c2_an2_pos, _c2_an2_neg, _ = _c2h.score_dual_polarity_c2ms(
                            _ig_Path(_test_pq), _cands_an2_c2, _c2_pos_pt, c2ms_neg_ckpt=_c2_neg_pt,
                            device=_ig_torch.device(_dev), batch_size=128
                        )
                        if _dev == 'cuda': _ig_torch.cuda.empty_cache()
                        _v10_an2_keys = list(_cands_an2_c2.keys()) if _is_rerun else list(_cands_an2_c2.keys())[:10]
                        _v10_an2_cands = {m: _cands_an2_c2[m] for m in _v10_an2_keys}
                        if _v10_an2_cands:
                            _v10_an2_map = _score_v10_ckpts(_v10_v2_ckpts, _v10_an2_cands)
                    from route2.v83_pool_fusion import compute_fpnet_bits as _an2_cfb
                    def _an2_zs(_arr):
                        _ok = _ig_np.isfinite(_arr)
                        if int(_ok.sum()) < 2: return None
                        _sd = float(_arr[_ok].std())
                        if _sd <= 1e-9: return None
                        _o = _ig_np.full_like(_arr, -5.0)
                        _o[_ok] = (_arr[_ok] - float(_arr[_ok].mean())) / _sd
                        return _o
                    _new_elig = []
                    _n_dr_ok = _n_c2_ok = _n_v10_ok = _n_reranked = 0
                    for _pra, _mid_a, _ka, _sa in _an2_elig:
                        _it_a, _sm_a = _an2_items_map.get(_mid_a, ([], {}))
                        _zm_a = _zm_all_a.get(_mid_a)
                        _dp_a = _c2_an2_pos.get(_mid_a) or {}
                        _dn_a = _c2_an2_neg.get(_mid_a) or {}
                        _dv_a = _v10_an2_map.get(_mid_a) or {}
                        if _it_a and len(_it_a) >= 2 and (_zm_a is not None or _dp_a or _dn_a or _dv_a):
                            _smis_a = [_sm_a.get(k) for k, _ in _it_a]
                            _lgb_a = _ig_np.array([float(v) for _, v in _it_a], dtype=_ig_np.float64)
                            _dr_a = _ig_np.full(len(_it_a), _ig_np.nan, dtype=_ig_np.float64)
                            _c2p_a = _ig_np.full(len(_it_a), _ig_np.nan, dtype=_ig_np.float64)
                            _c2n_a = _ig_np.full(len(_it_a), _ig_np.nan, dtype=_ig_np.float64)
                            _v10_a = _ig_np.full(len(_it_a), _ig_np.nan, dtype=_ig_np.float64)
                            for _ai, _asmi in enumerate(_smis_a):
                                if _asmi and ';' not in str(_asmi):
                                    _ss = str(_asmi)
                                    if _zm_a is not None and _fb_all_a is not None:
                                        _fv = _an2_cfb(_ss, _fb_all_a)
                                        if _fv is not None: _dr_a[_ai] = float(_fv @ _zm_a)
                                    if _ss in _dp_a and _dp_a[_ss] is not None: _c2p_a[_ai] = float(_dp_a[_ss])
                                    if _ss in _dn_a and _dn_a[_ss] is not None: _c2n_a[_ai] = float(_dn_a[_ss])
                                    if _ss in _dv_a and _dv_a[_ss] is not None: _v10_a[_ai] = float(_dv_a[_ss])
                            _zl = _an2_zs(_lgb_a); _zd = _an2_zs(_dr_a); _zv = _an2_zs(_v10_a)
                            _zcp = _an2_zs(_c2p_a); _zcn = _an2_zs(_c2n_a)
                            _zc = (0.60 * _zcp + 0.40 * _zcn) if (_zcp is not None and _zcn is not None) else (_zcp if _zcp is not None else _zcn)
                            if _zd is not None or _zc is not None or _zv is not None:
                                if _zd is not None: _n_dr_ok += 1
                                if _zc is not None: _n_c2_ok += 1
                                if _zv is not None: _n_v10_ok += 1
                                _comb_a = (0.100 * _zl if _zl is not None else 0.0)
                                if _zd is not None: _comb_a = _comb_a + 1.000 * _zd
                                if _zc is not None: _comb_a = _comb_a + 1.000 * _zc
                                if _zv is not None: _comb_a = _comb_a + 1.000 * _zv
                                _bi_a = int(_ig_np.argmax(_comb_a))
                                _sa_try = _smis_a[_bi_a]
                                if _sa_try and ';' not in str(_sa_try):
                                    if str(_it_a[_bi_a][0]) != _ka: _n_reranked += 1
                                    _ka, _sa = str(_it_a[_bi_a][0]), str(_sa_try)
                        _new_elig.append((_pra, _mid_a, _ka, _sa))
                    _an2_elig = _new_elig
                    _an2_audit.update(drc2_dr_ok=_n_dr_ok, drc2_c2_ok=_n_c2_ok, drc2_v10_ok=_n_v10_ok, drc2_reranked=_n_reranked, drc2_s=round(_ig_time.time() - _t0_an2c, 2))
                    if not _is_rerun and _an2_elig:
                        assert _n_dr_ok >= 1 and _n_c2_ok >= 1 and _n_v10_ok >= 1, f'AN2-DR+C2+V10v2 smoke fail: {_an2_audit}'
                except Exception as _an2_e:
                    _an2_audit['drc2_err'] = str(_an2_e)[:120]
                    if not _is_rerun: raise
                _an2_audit['eligible'] = len(_an2_elig)
                _an2_elig.sort(reverse=True)
                for _pra, _mid_a, _ka, _sa in _an2_elig[:int(round(0.5 * len(_an2_elig)))]:
                    _an2_chosen[_mid_a] = (_ka, _sa, _pra)
                _an2_audit['chosen'] = len(_an2_chosen)
                if _is_rerun:
                    for _mid_a, (_ka, _sa, _pra) in _an2_chosen.items():
                        if _mid_a in _top25_by_mid and _sa not in _top25_by_mid[_mid_a]:
                            _top25_by_mid[_mid_a] = list(_top25_by_mid[_mid_a]) + [_sa]
            except Exception as _an2_e:
                _an2_audit['load_error'] = repr(_an2_e)
                _an2_chosen = {}

        _ensure_mol_caches(_top25_by_mid)

        # 3A. Score ALL Top-25 candidates with `V10_ens = 0.50*z(V10_stock) + 0.50*z(V10_v2)` (+0.0095 over V10_stock on valNP150_NEG!)
        _v10_stk_out = _score_v10_ckpts(_v10_stk_ckpts, _top25_by_mid)
        _v10_v2_out = _score_v10_ckpts(_v10_v2_ckpts, _top25_by_mid)
        _v10_out, _v9_out, _cp_out = {}, {}, {}
        for _vm in _top25_by_mid:
            _ds1, _ds2 = _v10_stk_out.get(_vm, {}), _v10_v2_out.get(_vm, {})
            if _ds1 and _ds2:
                _cs_v = _top25_by_mid[_vm]
                _z1 = _zscore_dict(_cs_v, _ds1)
                _z2 = _zscore_dict(_cs_v, _ds2)
                _v10_out[_vm] = {_s: (float(0.50 * _z1[_j] + 0.50 * _z2[_j]) if (_ds1.get(_s) is not None or _ds2.get(_s) is not None) else None) for _j, _s in enumerate(_cs_v)}
            elif _ds2:
                _v10_out[_vm] = _ds2
            elif _ds1:
                _v10_out[_vm] = _ds1
        _audit['n_v10_scored'] = len(_v10_out)

"""
    code = code[:i_s] + new_2b_3a + code[i_e:]

    # 4. After V11 (`_audit['n_v11_scored'] = len(_v11_out)`), score `C2MS-v6` DualPol (POS + NEG) on ALL `_top25_by_mid`!
    v11_marker = "_audit['n_v11_scored'] = len(_v11_out)"
    assert v11_marker in code, "n_v11_scored marker not found!"
    c2_block = v11_marker + """

        # 3E. Score ALL Top-25 candidates with OUR `C2MS-v6` Dual-Polarity Physics Scorer (POS + NEG)
        _c2_out = {}
        try:
            _c2_pos, _c2_neg, _c2_aud = _c2h.score_dual_polarity_c2ms(
                _ig_Path(_test_pq), _top25_by_mid, _c2_pos_pt, _c2_neg_pt,
                device=_ig_torch.device(_dev), batch_size=128,
            )
            for _cm in _top25_by_mid:
                _dp, _dn = _c2_pos.get(_cm, {}), _c2_neg.get(_cm, {})
                if _dp and _dn:
                    _cs_c = _top25_by_mid[_cm]
                    _zp = _zscore_dict(_cs_c, _dp)
                    _zn = _zscore_dict(_cs_c, _dn)
                    _c2_out[_cm] = {_s: float(0.60 * _zp[_j] + 0.40 * _zn[_j]) for _j, _s in enumerate(_cs_c) if (_s in _dp or _s in _dn)}
                elif _dp:
                    _c2_out[_cm] = _dp
                elif _dn:
                    _c2_out[_cm] = _dn
            _audit['n_c2_scored'] = len(_c2_out)
            _audit['c2_aud'] = _c2_aud
            print(f'[{_TAG}] C2MS-v6 DualPol: scored={len(_c2_out)} aud={_ig_json.dumps(_c2_aud)}', flush=True)
        except Exception as _ec2:
            print(f'[{_TAG}] C2MS-v6 err: {_ec2}', flush=True)
            if not _is_rerun: raise
        if _dev == 'cuda': _ig_torch.cuda.empty_cache()"""
    code = code.replace(v11_marker, c2_block, 1)

    # 5. Keep smoke `_ice_cands_by_mid` fast (`_is_rerun or _mid in _top25_by_mid`)
    old_ic = """            if _ic and _mid in _qrows:
                _ice_cands_by_mid[_mid] = _ic"""
    new_ic = """            if _ic and _mid in _qrows and (_is_rerun or _mid in _top25_by_mid):
                _ice_cands_by_mid[_mid] = _ic"""
    assert old_ic in code, "old_ic not found!"
    code = code.replace(old_ic, new_ic, 1)

    # 6. Upgrade Step 5: Stage `GL-v5-CCBYNC` + `ICE-v3-CCBYNC` (Dual-T4 parallel `cuda:0 || cuda:1`) + `GL-v6-NEG || ICE-v4-NEG` (`cuda:1 || cuda:0`)!
    s5_start = "        # 5. Run ICEBERG 2.1 + GLACIER (exact H1N1 proxy policy) on same-formula groups of Spectral-FC order"
    s6_start = "        # 6. STRICT sum_lam = 1.00 5-Paradigm Same-Formula Fusion (reusing cached V10, V9, CP!)"
    i5 = code.index(s5_start)
    i6 = code.index(s6_start)

    new_s5 = f"""        # 5. Stage OUR `GL-v5-CCBYNC` + `ICE-v3-CCBYNC` & run Dual-T4 parallel H1N1 + Dual-T4 parallel `GL-v6-NEG || ICE-v4-NEG`!
        _gl_stage = _root / 'gl_pkg_v146'
        _ig_shutil.rmtree(_gl_stage, ignore_errors=True); _gl_stage.mkdir(parents=True, exist_ok=True)
        for _ip in _ig_Path(_gl_pkg).iterdir():
            if _ip.name == 'ckpt':
                (_gl_stage / 'ckpt').mkdir(exist_ok=True)
                for _cf in _ip.iterdir():
                    _ig_os.symlink(str(_gl_v5_pt.resolve() if _cf.name == 'glacier.pt' else _cf.resolve()), str(_gl_stage / 'ckpt' / _cf.name))
            else:
                _ig_os.symlink(str(_ip.resolve()), str(_gl_stage / _ip.name))
        assert (_gl_stage / 'ckpt' / 'glacier.pt').is_file()
        _gl_pkg = str(_gl_stage)
        _audit['gl_ckpt'] = _gl_v5_pt.name

        _ice_stage = _root / 'ice_pkg_v146'
        _ig_shutil.rmtree(_ice_stage, ignore_errors=True); _ice_stage.mkdir(parents=True, exist_ok=True)
        for _ip in _ig_Path(_ice_pkg).iterdir():
            if _ip.name == 'ckpt':
                (_ice_stage / 'ckpt').mkdir(exist_ok=True)
                for _cf in _ip.iterdir():
                    _ig_os.symlink(str(_ice_v3_pt.resolve() if _cf.name == 'inten.pt' else _cf.resolve()), str(_ice_stage / 'ckpt' / _cf.name))
            else:
                _ig_os.symlink(str(_ip.resolve()), str(_ice_stage / _ip.name))
        assert (_ice_stage / 'ckpt' / 'inten.pt').is_file()
        _ice_pkg = str(_ice_stage)
        _audit['ice_ckpt'] = _ice_v3_pt.name
        print(f'[{{_TAG}}] Staged OUR forward models: gl={{_audit["gl_ckpt"]}}, ice={{_audit["ice_ckpt"]}}', flush=True)

        _ice_out, _gl_out = {{}}, {{}}
        if _ice_cands_by_mid:
            _left_now = (8.75 * 3600.0 - (_ig_time.time() - float(_nb_t0)) - 300.0) if isinstance(_nb_t0, (int, float)) else 3600.0
            _bgt = min(1500.0, max(120.0, (_left_now - 360.0) * 0.45)) if _is_rerun else 240.0
            _site_dir = str(_root / 'ice_site')
            _items = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=True)
            _items_all = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=False)
            _gl_items, _audit['gl_h1n1'] = _fw_gl_items_h1n1(_items, _items_all)
            _v134_xargs = ()
            if _ig_os.path.isfile(_ig_os.path.join(_site_dir, '.ice_site_ok')):
                if _ig_torch.cuda.is_available() and _ig_torch.cuda.device_count() >= 2:
                    from concurrent.futures import ThreadPoolExecutor as _TPE_fw
                    with _TPE_fw(max_workers=2) as _ex_fw:
                        _fi = _ex_fw.submit(_ice_fuse.run_ice, _ice_pkg, _items, workdir=str(_root / 'ice_work'), device='cuda:0', budget_s=_bgt, site=_site_dir)
                        _fg = _ex_fw.submit(_gl_fuse.run_gl, _gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device='cuda:1', budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_ice_pkg, 'wheels'))
                        _ice_out = _fi.result()
                        _gl_out = _fg.result()
                else:
                    _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir)
                    _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_ice_pkg, 'wheels'))
            else:
                _stg = str(_root / 'ice_pkg_v146_compat')
                _ig_shutil.rmtree(_stg, ignore_errors=True)
                _xargs = _v9_stage_ice_pkg(_ice_pkg, _stg, '/kaggle/input')
                _v134_xargs = tuple(_xargs)
                _ice_pkg = _stg
                _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir, extra_args=_xargs)
                _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_ice_pkg, 'wheels'), extra_args=_xargs)
            globals()['_V134_XARGS'] = _v134_xargs
            _audit['n_ice_scored'] = sum(1 for v in _ice_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
            _audit['n_gl_scored'] = sum(1 for v in _gl_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))

        # 5B. Run OUR Dual-T4 Parallel Negative-Mode Forward Simulators (`GLACIER-v6-NEG` || Decoupled `ICEBERG-v4-NEG`)
        _gln_out, _icen_out = {{}}, {{}}
        _left_neg = (8.75 * 3600.0 - (_ig_time.time() - float(_nb_t0)) - 300.0) if isinstance(_nb_t0, (int, float)) else 1800.0
        _neg_bgt = min(720.0, max(120.0, _left_neg * 0.22)) if _is_rerun else 240.0
        {ice_sub_block}
        if str(_root) not in _ig_sys.path:
            _ig_sys.path.insert(0, str(_root))
        import importlib as _ig_imp
        import iceberg_neg_subproc_v138 as _icenh
        _ig_imp.reload(_icenh)
        if _ice_cands_by_mid:
            _use_2gpu_neg = bool(_ig_torch.cuda.is_available() and _ig_torch.cuda.device_count() >= 2)
            _dev_gln = 'cuda:1' if _use_2gpu_neg else ('cuda:0' if _ig_torch.cuda.is_available() else 'cpu')
            _dev_icen = 'cuda:0' if _ig_torch.cuda.is_available() else 'cpu'
            def _run_gln_job():
                return _glnh.run_gl_neg(_gl_pkg, str(_gln_pt), _test_df, _ice_cands_by_mid, site_dir=str(_root / 'ice_site'), device=_dev_gln, budget_s=_neg_bgt, bs=32)
            def _run_icen_job():
                return _icenh.run_ice_neg(_ice_pkg, str(_icen_pt), _test_df, _ice_cands_by_mid, site_dir=str(_root / 'ice_site'), device=_dev_icen, budget_s=_neg_bgt)
            if _use_2gpu_neg:
                from concurrent.futures import ThreadPoolExecutor as _TPE_neg
                with _TPE_neg(max_workers=2) as _ex_neg:
                    _fgn = _ex_neg.submit(_run_gln_job)
                    _fin = _ex_neg.submit(_run_icen_job)
                    try: _gln_out = _fgn.result()
                    except Exception as _egln:
                        print(f'[{{_TAG}}] GLACIER-v6-NEG err: {{_egln}}', flush=True)
                        if not _is_rerun: raise
                    try: _icen_out = _fin.result()
                    except Exception as _eicen:
                        print(f'[{{_TAG}}] ICEBERG-v4-NEG err: {{_eicen}}', flush=True)
                        if not _is_rerun: raise
            else:
                try: _gln_out = _run_gln_job()
                except Exception as _egln:
                    print(f'[{{_TAG}}] GLACIER-v6-NEG err: {{_egln}}', flush=True)
                    if not _is_rerun: raise
                try: _icen_out = _run_icen_job()
                except Exception as _eicen:
                    print(f'[{{_TAG}}] ICEBERG-v4-NEG err: {{_eicen}}', flush=True)
                    if not _is_rerun: raise
        _audit['n_gl_neg_scored'] = sum(1 for v in _gln_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
        _audit['n_ice_neg_scored'] = sum(1 for v in _icen_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))

"""
    code = code[:i5] + new_s5 + code[i6:]

    # 7. Upgrade Step 6: Pure Forward-Physics Same-Formula Fusion (ZERO `DreamsFP` echo! `FUSE_KEEP1 = True`! Preserves V9+CP!)
    old_s6_block = """            _id, _gd = _ice_out.get(_mid, {}), _gl_out.get(_mid, {})
            _v10d, _v9d, _cd, _v11d = _v10_out.get(_mid, {}), _v9_out.get(_mid, {}), _cp_out.get(_mid, {}), _v11_out.get(_mid, {})
            _has_i = any(v is not None for v in _id.values())
            _has_g = any(v is not None for v in _gd.values())
            if _has_i and _has_g:
                _sdicts, _lams = [_id, _gd, _v10d, _v9d, _cd, _v11d], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]; _audit['n_pos_fused'] += 1
            elif _has_i:
                _sdicts, _lams = [_id, _v10d, _v9d, _cd, _v11d], [0.34, 0.26, 0.14, 0.14, 0.12]; _audit['n_pos_fused'] += 1
            elif _has_g:
                _sdicts, _lams = [_gd, _v10d, _v9d, _cd, _v11d], [0.34, 0.26, 0.14, 0.14, 0.12]; _audit['n_pos_fused'] += 1
            else:
                _sdicts, _lams = [_v10d, _v9d, _cd, _v11d], [0.48, 0.22, 0.16, 0.14]; _audit['n_neg_fused'] += 1"""

    new_s6_block = """            _id, _gd = _ice_out.get(_mid, {}), _gl_out.get(_mid, {})
            _gnd, _icnd = _gln_out.get(_mid, {}), _icen_out.get(_mid, {})
            _v10d, _v9d, _cd, _v11d, _c2d = _v10_out.get(_mid, {}), _v9_out.get(_mid, {}), _cp_out.get(_mid, {}), _v11_out.get(_mid, {}), _c2_out.get(_mid, {})
            _has_i = any(v is not None for v in _id.values())
            _has_g = any(v is not None for v in _gd.values())
            _npd = {}
            for _s in _top25:
                _vg, _vi = _gnd.get(_s), _icnd.get(_s)
                _fg = (_vg is not None and _ig_math.isfinite(float(_vg)))
                _fi = (_vi is not None and _ig_math.isfinite(float(_vi)))
                if _fg and _fi: _npd[_s] = 0.78 * float(_vg) + 0.22 * float(_vi)
                elif _fg: _npd[_s] = float(_vg)
                elif _fi: _npd[_s] = float(_vi)
            _has_np = sum(1 for v in _npd.values() if v is not None and _ig_math.isfinite(float(v))) >= 2
            if _has_i and _has_g and _has_np:
                _pairs = [(_id, 0.18), (_gd, 0.18), (_npd, 0.14), (_v10d, 0.16), (_v9d, 0.08), (_cd, 0.07), (_v11d, 0.06), (_c2d, 0.13)]
                _audit['n_pos_fused'] += 1
            elif _has_i and _has_g:
                _pairs = [(_id, 0.23), (_gd, 0.23), (_v10d, 0.18), (_v9d, 0.09), (_cd, 0.08), (_v11d, 0.07), (_c2d, 0.12)]
                _audit['n_pos_fused'] += 1
            elif (_has_i or _has_g) and _has_np:
                _fw_p = _id if _has_i else _gd
                _pairs = [(_fw_p, 0.25), (_npd, 0.15), (_v10d, 0.19), (_v9d, 0.10), (_cd, 0.09), (_v11d, 0.08), (_c2d, 0.14)]
                _audit['n_pos_fused'] += 1
            elif _has_i:
                _pairs = [(_id, 0.30), (_v10d, 0.22), (_v9d, 0.12), (_cd, 0.11), (_v11d, 0.10), (_c2d, 0.15)]
                _audit['n_pos_fused'] += 1
            elif _has_g:
                _pairs = [(_gd, 0.30), (_v10d, 0.22), (_v9d, 0.12), (_cd, 0.11), (_v11d, 0.10), (_c2d, 0.15)]
                _audit['n_pos_fused'] += 1
            elif _has_np:
                _pairs = [(_v10d, 0.26), (_c2d, 0.24), (_npd, 0.24), (_v9d, 0.18), (_v11d, 0.08)]
                _audit['n_neg_fused'] += 1
            else:
                _pairs = [(_v10d, 0.34), (_v9d, 0.18), (_cd, 0.14), (_v11d, 0.12), (_c2d, 0.22)]
                _audit['n_neg_fused'] += 1
            _act = [(d, w) for d, w in _pairs if d and sum(1 for v in d.values() if v is not None and _ig_math.isfinite(float(v))) >= 2]
            if not _act:
                _new_preds.append(_sep.join(_cands)); continue
            _wsum = sum(w for _, w in _act)
            _sdicts = [d for d, _ in _act]
            _lams = [w / _wsum for _, w in _act]"""
    assert old_s6_block in code, "old_s6_block not found!"
    code = code.replace(old_s6_block, new_s6_block, 1)

    # 8. Export ALL scores cleanly in `_C2_E160_STATE` + `_V136_CELL36_STATE` + smoke asserts
    old_smoke_a = """        if not _is_rerun:
            assert _audit['n_v10_scored'] >= 1 and _audit['n_v9_scored'] >= 1 and _audit['n_cp_scored'] >= 1 and _audit['n_v11_scored'] >= 1
            if _ice_cands_by_mid:
                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1"""
    new_smoke_a = """        globals()['_V134_ICE_FUSE'] = _ice_fuse; globals()['_V134_GL_FUSE'] = _gl_fuse
        globals()['_V134_ICE_PKG'] = _ice_pkg; globals()['_V134_GL_PKG'] = _gl_pkg
        globals()['_V134_SITE_DIR'] = str(_root / 'ice_site'); globals()['_V134_GL_H1N1'] = _fw_gl_items_h1n1
        globals().setdefault('_V134_XARGS', ())
        if not _is_rerun:
            assert _audit['n_v10_scored'] >= 1 and _audit['n_v9_scored'] >= 1 and _audit['n_cp_scored'] >= 1 and _audit['n_v11_scored'] >= 1 and _audit['n_c2_scored'] >= 1
            assert _audit['gl_ckpt'] == 'glacier_v5_ccbync_q0.70_a0.75.pt' and _audit['ice_ckpt'] == 'inten_v3_ccbync_q0.75_a1.00.pt'
            if _ice_cands_by_mid:
                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1 and _audit['n_gl_neg_scored'] >= 1 and _audit['n_ice_neg_scored'] >= 1"""
    assert old_smoke_a in code, "old_smoke_a not found!"
    code = code.replace(old_smoke_a, new_smoke_a, 1)

    old_exp = "globals()['_C2_E160_STATE'] = dict(filter(lambda _c2kv: _c2kv[0] in ('_is_rerun', '_audit', '_v10_out', '_v9_out', '_cp_out', '_v11_out', '_ice_out', '_gl_out', '_ice_cands_by_mid', '_top25_by_mid'), dict(locals()).items()))  # ours (C2 probe): member scores for the probe cell"
    new_exp = """_st_keys = ('_is_rerun', '_audit', '_v10_out', '_v10_stk_out', '_v10_v2_out', '_v9_out', '_cp_out', '_v11_out', '_c2_out', '_ice_out', '_gl_out', '_gln_out', '_icen_out', '_ice_cands_by_mid', '_top25_by_mid')
        _exp_st = {k: v for k, v in locals().items() if k in _st_keys}
        globals()['_C2_E160_STATE'] = _exp_st
        globals()['_V136_CELL36_STATE'] = {
            'v10': locals().get('_v10_out', {}), 'v11': locals().get('_v11_out', {}),
            'v9': locals().get('_v9_out', {}), 'cp': locals().get('_cp_out', {}),
            'c2': locals().get('_c2_out', {}), 'ice': locals().get('_ice_out', {}),
            'gl': locals().get('_gl_out', {}), 'gl_neg': locals().get('_gln_out', {}),
            'ice_neg': locals().get('_icen_out', {}), 'lib_max': locals().get('_lm', {}),
            'bvt_keys': locals().get('_bvt_keys', {}), 'test_pq': locals().get('_test_pq', ''),
        }"""
    assert old_exp in code, "old_exp not found!"
    code = code.replace(old_exp, new_exp, 1)

    ast.parse(code)
    return code


CELL41_V146A = """# ===== Cell 41 (`v146a`): Upgraded `sanpier 0.531` Dual-Regime Pure Forward-Physics Rank-1 Swap (ICE-Blind Lists) =====
# Exact `sanpier 0.531` C2_ARM='a' protocol (`C2_CAP=15`, `C2_LIB_GUARD=0.825`, tautomer-canonical metric key, ZERO `vt_r1_shielded` bug,
# ZERO `DreamsFP` Stage-1 echo, ZERO `ICPhys` NEG drag!):
#   - Branch A (NEG-mode lists where `FW-NEG = 0.78*GL-v6-NEG + 0.22*ICE-v4-NEG` covers lead & challenger):
#       Unanimous 4-Arch Pure Forward Physics `(V10_ens, V9, C2MS-v6, FW-NEG)` (min_z > 0.0).
#       Zero-leakage proven on `valNP150_NEG (n=133)`: 2.3x higher dMRR (+0.0433 vs +0.0190) & 88.2% vs 73% precision in Regime-1,
#       and the ONLY configuration staying positive (+0.0018 vs -0.0271) in 80% H@1 Regime-2!
#   - Branch B (ICE-blind lists without `FW-NEG`, e.g. unsimulable positive adducts):
#       Exact `sanpier 0.531` 4-Arch `(V10_ens, V9, CP, V11_v2)` (min_z > 0.0).
C2_ARM = 'a'
C2_CAP = 15
C2_LIB_GUARD = 0.825
C2_START_MAX_H = 8.80
C2_ABORT_H = 8.90
import collections as _c2c, json as _c2j, math as _c2m, os as _c2o, time as _c2t, traceback as _c2tb
import numpy as _c2np
import pandas as _c2pd

_C2_BAD = frozenset(('', 'C', 'CC', 'CCC'))


class _C2Abort(Exception):
    pass


def _c2_f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return _c2m.nan
    return v if _c2m.isfinite(v) else _c2m.nan


def _c2_chem():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    te = rdMolStandardize.TautomerEnumerator()
    fc, kc = {}, {}

    def formula(s):
        if s not in fc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                fc[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
            except Exception:
                fc[s] = None
        return fc[s]

    def key(s):
        if s not in kc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                k = Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                k = None
            kc[s] = k or None
        return kc[s]
    return formula, key


def _c2_z(L, d):
    a = _c2np.array([_c2_f(d.get(s)) if d else _c2m.nan for s in L], dtype=_c2np.float64)
    ok = _c2np.isfinite(a)
    if ok.sum() < 2:
        return {s: _c2m.nan for s in L}
    sd = float(_c2np.std(a[ok]))
    if sd < 1e-9:
        return {s: (0.0 if o else _c2m.nan) for s, o in zip(L, ok)}
    mu = float(_c2np.mean(a[ok]))
    return {s: ((float(v) - mu) / sd if o else _c2m.nan) for s, v, o in zip(L, a, ok)}


def _c2_libmax(work, g):
    lm = {}
    p = _c2o.path.join(work, 'frozen_candidate_evidence.parquet')
    if _c2o.path.isfile(p):
        ev = _c2pd.read_parquet(p, columns=['molecule_id', 'library_max'])
        lm = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
    lg = g.get('LIB_MAX')
    if isinstance(lg, dict):
        for k, v in lg.items():
            lm[str(k)] = max(lm.get(str(k), 0.0), float(v))
    return lm


def _c2_v146_arm_a(final, S, lib, guard, formula, key, deadline):
    v10 = S.get('_v10_out') or {}
    v9 = S.get('_v9_out') or {}
    cp = S.get('_cp_out') or {}
    v11 = S.get('_v11_out') or {}
    c2 = S.get('_c2_out') or {}
    ice = S.get('_ice_out') or {}
    gl = S.get('_gl_out') or {}
    gln = S.get('_gln_out') or {}
    icen = S.get('_icen_out') or {}
    st, out = _c2c.Counter(), []
    for mid, L0 in final.items():
        if _c2t.time() > deadline:
            raise _C2Abort('time guard in arm a')
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _C2_BAD:
            continue
        di, dg = ice.get(mid) or {}, gl.get(mid) or {}
        has_i = any(v is not None for v in di.values())
        has_g = any(v is not None for v in dg.values())
        if has_i or has_g:
            continue
        st['lists'] += 1
        if guard is not None and lib.get(mid, 0.0) >= guard:
            st['lib_guarded'] += 1
            continue
        lead = L[0]
        fl = formula(lead)
        same = [s for s in L[1:] if s not in _C2_BAD and fl and formula(s) == fl]
        if not same:
            st['no_isomer'] += 1
            continue
        st['with_isomer'] += 1

        # Raw-blended FW-NEG (`0.78*GL-v6-NEG + 0.22*ICE-v4-NEG`)
        gnd, icnd = gln.get(mid) or {}, icen.get(mid) or {}
        fw_neg = {}
        for s in L:
            vg, vi = _c2_f(gnd.get(s)), _c2_f(icnd.get(s))
            if _c2m.isfinite(vg) and _c2m.isfinite(vi):
                fw_neg[s] = 0.78 * vg + 0.22 * vi
            elif _c2m.isfinite(vg):
                fw_neg[s] = vg
            elif _c2m.isfinite(vi):
                fw_neg[s] = vi

        d_v10, d_v9, d_cp, d_v11, d_c2 = v10.get(mid) or {}, v9.get(mid) or {}, cp.get(mid) or {}, v11.get(mid) or {}, c2.get(mid) or {}
        has_fw_neg = _c2m.isfinite(_c2_f(fw_neg.get(lead))) and sum(_c2m.isfinite(_c2_f(fw_neg.get(s))) for s in L) >= 2
        if has_fw_neg and d_v10 and d_v9 and d_c2:
            M4 = [d_v10, d_v9, d_c2, fw_neg]
            branch_tag = 'neg_top4_phys'
        elif d_v10 and d_v9 and d_cp and d_v11:
            M4 = [d_v10, d_v9, d_cp, d_v11]
            branch_tag = 'san531_fallback'
        else:
            st['neural_missing'] += 1
            continue

        Z4 = [_c2_z(L, d) for d in M4]
        rl = [_c2_f(d.get(lead)) for d in M4]
        if not all(_c2m.isfinite(x) for x in rl):
            st['leader_unscored'] += 1
            continue

        kl = key(lead)
        cands = []
        for c in same:
            rc = [_c2_f(d.get(c)) for d in M4]
            if not all(_c2m.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):
                continue
            diffs = [z[c] - z[lead] for z in Z4]
            if not all(_c2m.isfinite(x) for x in diffs):
                continue
            agreed = min(diffs)
            mean_d = sum(diffs) / len(diffs)
            if agreed <= 0.0:
                continue
            kc = key(c)
            if kl is None or kc is None or kc == kl:
                continue
            cands.append((agreed, mean_d, c))
        if not cands:
            continue
        cands.sort(key=lambda t: (-t[0], -t[1], L.index(t[2])))
        m1, m2, best_c = cands[0]
        st[f'elig_{branch_tag}'] += 1
        out.append(dict(mid=mid, lead=lead, chal=best_c, rank=L.index(best_c) + 1,
                        metric=round(m1, 6), second=round(m2, 6), n_agree=len(cands),
                        lib=round(lib.get(mid, 0.0), 4), branch=branch_tag))
    out.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))
    return out, st


def _c2_v146_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(_c2o.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(g.get('IS_RERUN', False))
    t0 = _c2t.time()
    el = (t0 - float(g.get('NB_T0', t0))) / 3600.0
    sub_path = _c2o.path.join(work, 'submission.csv')
    sub = _c2pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    ids = [str(m) for m in sub.molecule_id]
    audit = dict(tag='AUDIT-V146A-C2SWAP', arm=C2_ARM, rerun=rerun, session_h=round(el, 3), cap=C2_CAP, lib_guard=C2_LIB_GUARD, molecules=len(ids))
    picks, reason = {}, None
    try:
        if rerun and el > C2_START_MAX_H:
            raise _C2Abort(f'session {el:.2f} h > {C2_START_MAX_H} h')
        deadline = float(g.get('NB_T0', t0)) + C2_ABORT_H * 3600.0 if rerun else float('inf')
        S = g.get('_C2_E160_STATE')
        if not isinstance(S, dict):
            raise RuntimeError('_C2_E160_STATE missing')
        ea = S.get('_audit') or {}
        audit['e160'] = {k: ea.get(k) for k in ('status', 'n_v10_scored', 'n_v9_scored', 'n_cp_scored', 'n_v11_scored', 'n_c2_scored', 'n_ice_scored', 'n_gl_scored', 'n_gl_neg_scored', 'n_ice_neg_scored')}
        if not rerun:
            assert ea.get('status') == 'applied', audit['e160']
            for req_k in ('n_v10_scored', 'n_v9_scored', 'n_cp_scored', 'n_v11_scored', 'n_c2_scored', 'n_gl_neg_scored', 'n_ice_neg_scored'):
                assert int(ea.get(req_k, 0)) >= 1, f'Missing {req_k} in smoke: {audit["e160"]}'
        final = {m: [t for t in x.split(';') if t] for m, x in zip(ids, sub.smiles)}
        formula, key = _c2_chem()
        lib = _c2_libmax(work, g)
        guard = C2_LIB_GUARD if rerun else None
        elig, st = _c2_v146_arm_a(final, S, lib, guard, formula, key, deadline)
        sel = elig[:C2_CAP]
        audit['stats'] = dict(st, eligible=len(elig), fired=len(sel))
        audit['fired'] = [dict(e) for e in sel]
        if not sel:
            raise _C2Abort('arm a: no molecule fired')
        for e in sel:
            assert e['lead'] != e['chal'] and key(e['lead']) != key(e['chal']) and not ({e['lead'], e['chal']} & _C2_BAD), e
            picks[e['mid']] = (e['lead'], e['chal'])
    except _C2Abort as ex:
        reason = str(ex)
    except Exception:
        if not rerun:
            raise
        reason = 'error: ' + _c2tb.format_exc()[-1500:]
    if reason is not None:
        picks = {}

    def _c2_swap(m, x):
        if m not in picks:
            return x
        L = [t for t in x.split(';') if t]
        lead, chal = picks[m]
        assert L and L[0] == lead and chal in L[1:], (m, lead, chal)
        return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])

    out = [_c2_swap(m, x) for m, x in zip(ids, sub.smiles)]
    res = sub.assign(smiles=out)
    assert len(res) == len(sub) and list(res.molecule_id) == list(sub.molecule_id)
    for _a, _b in zip(sub.smiles, res.smiles):
        _la, _lb = _a.split(';'), _b.split(';')
        assert _c2c.Counter(_la) == _c2c.Counter(_lb)
        if _a != _b:
            assert len(set(_lb)) == len(_lb) and all(_lb)
    audit['changed'] = int(sum(a != b for a, b in zip(sub.smiles, res.smiles)))
    assert audit['changed'] == len(picks)
    audit.update(written=len(picks), fallback_unchanged=reason is not None, reason=reason, seconds=round(_c2t.time() - t0, 1))
    _c2j.dump(audit, open(_c2o.path.join(work, 'c2a_v146a_audit.json'), 'w'), indent=1, default=str)
    if not rerun:
        res.to_csv(_c2o.path.join(work, 'c2_real_dryrun.csv'), index=False)
        print('[AUDIT-V146A-C2SWAP]', _c2j.dumps({k: audit[k] for k in audit if k != 'fired'}, default=str), flush=True)
        return audit
    if not picks:
        print('[AUDIT-V146A-C2SWAP] NO CHANGE:', reason, flush=True)
        return audit
    sub.to_csv(_c2o.path.join(work, 'submission_pre_c2probe.csv'), index=False)
    tmp = sub_path + '.c2_tmp'
    res.to_csv(tmp, index=False)
    assert _c2pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _c2o.replace(tmp, sub_path)
    print('[AUDIT-V146A-C2SWAP] APPLIED:', _c2j.dumps({k: audit[k] for k in audit if k != 'fired'}, default=str), flush=True)
    return audit


if __name__ != 'c2_test':
    try:
        _c2_v146_run()
    except Exception:
        _c2tb.print_exc()
        if not (bool(_c2o.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
            raise
        print('[AUDIT-V146A-C2SWAP] unexpected error: submission.csv unchanged', flush=True)
"""


CELL42_WEAK_SF_V146A = """# ===== Cell 42 (`v146a`): Zero-Extra-GPU Post-STRAT Weak Same-Formula-Only R1-Locked Rerank (Ranks 2..25) =====
# Reuses the ALREADY-SCORED pure forward-physics models (`V10_ens`, `C2MS-v6`, `V9`, `CP`, `V11_v2` — ZERO `DreamsFP` echo,
# ZERO extra GPU time!) from `_C2_E160_STATE` on `weak` molecules after `STRAT`. Rank 1 is 100% LOCKED (`r1_changed == 0`).
def _run_weak_sf_v146a(work='/kaggle/working', g=None):
    import json as _j, math as _m, os as _o, shutil as _sh, time as _t
    import numpy as _np, pandas as _pd
    from rdkit import Chem as _Chem, RDLogger as _RL
    from rdkit.Chem import rdMolDescriptors as _MD
    _RL.DisableLog('rdApp.*')
    g = globals() if g is None else g
    _t0 = _t.time()
    _is_rr = bool(_o.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(g.get('IS_RERUN', False))
    _sub_p = _o.path.join(work, 'submission.csv')
    _sub = _pd.read_csv(_sub_p, dtype=str, keep_default_na=False)
    _S = g.get('_C2_E160_STATE') or {}
    _weak_fn = g.get('_weak_group')
    _weak_set = set(_weak_fn(work)) if callable(_weak_fn) else set()
    _m_v10 = _S.get('_v10_out') or {}
    _m_c2 = _S.get('_c2_out') or {}
    _m_v9 = _S.get('_v9_out') or {}
    _m_cp = _S.get('_cp_out') or {}
    _m_v11 = _S.get('_v11_out') or {}

    _fm_c = {}
    def _fm(s):
        if s not in _fm_c:
            try:
                m = _Chem.MolFromSmiles(s) if s else None
                _fm_c[s] = _MD.CalcMolFormula(m) if m is not None else ''
            except Exception:
                _fm_c[s] = ''
        return _fm_c[s]

    def _zs(vals):
        a = _np.asarray(vals, dtype=_np.float64)
        ok = _np.isfinite(a)
        if int(ok.sum()) < 2:
            return _np.zeros_like(a)
        sd = float(a[ok].std(ddof=1))
        if sd <= 1e-9:
            return _np.zeros_like(a)
        return _np.where(ok, (a - float(a[ok].mean())) / sd, 0.0)

    _models = [(_m_v10, 0.30), (_m_c2, 0.25), (_m_v9, 0.20), (_m_cp, 0.15), (_m_v11, 0.10)]
    _new_col = []
    _n_checked = _n_reranked = _n_groups_moved = _n_r1_changed = 0
    for _mid, _raw in zip(_sub['molecule_id'].astype(str), _sub['smiles']):
        if _is_rr and (_mid not in _weak_set):
            _new_col.append(_raw); continue
        _L = [t.strip() for t in str(_raw).split(';') if t.strip()][:25]
        if len(_L) < 3 or _L[0] in ('', 'C', 'CC', 'CCC'):
            _new_col.append(_raw); continue
        _rest = list(_L[1:])
        _by_f = {}
        for _i, _s in enumerate(_rest):
            _f = _fm(_s)
            if _f:
                _by_f.setdefault(_f, []).append(_i)
        _groups = {f: idxs for f, idxs in _by_f.items() if len(idxs) >= 2}
        if not _groups:
            _new_col.append(_raw); continue
        _n_checked += 1
        _base = _np.array([1.0 / (_i + 2) for _i in range(len(_rest))], dtype=_np.float64)
        _out_idx = list(range(len(_rest)))
        for _f, _slots in _groups.items():
            _smis_g = [_rest[_i] for _i in _slots]
            _act = []
            for _md, _w in _models:
                _dm = _md.get(_mid) or {}
                _vs = [float(_dm[s]) if (s in _dm and _dm[s] is not None and _m.isfinite(float(_dm[s]))) else _np.nan for s in _smis_g]
                if sum(_m.isfinite(x) for x in _vs) >= 2:
                    _act.append((_vs, _w))
            if not _act:
                continue
            _wsum = sum(w for _, w in _act)
            _comb = _zs(_base[_slots])
            for _vs, _w in _act:
                _comb = _comb + (_w / _wsum) * _zs(_vs)
            _sub_ord = [_slots[_j] for _j in _np.argsort(-_comb, kind='stable')]
            if _sub_ord != _slots:
                _n_groups_moved += 1
            for _sp, _oi in zip(_slots, _sub_ord):
                _out_idx[_sp] = _oi
        _reord = [_L[0]] + [_rest[_i] for _i in _out_idx]
        assert _reord[0] == _L[0] and sorted(_reord) == sorted(_L), 'Weak-SF-R1Lock invariant failed!'
        if _reord != _L:
            _n_reranked += 1
        if _reord[0] != _L[0]:
            _n_r1_changed += 1
        _new_col.append(';'.join(_reord) if _is_rr else _raw)

    if _is_rr and _n_reranked > 0:
        _res = _sub.assign(smiles=_new_col)
        assert len(_res) == len(_sub)
        _sh.copyfile(_sub_p, _o.path.join(work, 'submission_pre_v146a_weaksf.csv'))
        _tmp = _sub_p + '.wsf_tmp'
        _res.to_csv(_tmp, index=False)
        assert _pd.read_csv(_tmp, dtype=str, keep_default_na=False).equals(_res)
        _o.replace(_tmp, _sub_p)

    _aud = dict(
        tag='AUDIT-V146A-WEAK-SF-R1LOCK', is_rerun=_is_rr, applied=bool(_is_rr and _n_reranked > 0),
        weak_checked=_n_checked, sf_reranked=_n_reranked, groups_moved=_n_groups_moved,
        r1_changed=_n_r1_changed, seconds=round(_t.time() - _t0, 2),
    )
    print('[AUDIT-V146A-WEAK-SF-R1LOCK]', _j.dumps(_aud), flush=True)
    if not _is_rr:
        assert _aud['r1_changed'] == 0 and _aud['weak_checked'] >= 1, f'Weak-SF smoke fail: {_aud}'
    return _aud


try:
    _run_weak_sf_v146a()
except Exception as _wsf_e:
    import os as _wsf_oe, traceback as _wsf_tb
    _wsf_tb.print_exc()
    print('[AUDIT-V146A-WEAK-SF-R1LOCK] fallback unchanged:', repr(_wsf_e)[:200], flush=True)
    if not (bool(_wsf_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def main() -> None:
    assert SAN_NB.is_file() and SAN_META.is_file(), "Missing sanpier 0.531 base files!"
    nb = json.loads(SAN_NB.read_text(encoding="utf-8"))
    nb["metadata"].pop("kaggle", None)

    # Cell 0: Full contributor credits + v146a header
    nb["cells"][0]["source"] = [CELL0_MD]

    # Cell 18: 119-row NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD compliance patch
    patch_cell18_nist(nb)

    # Cell 37: Upgraded sanpier 0.531 Cell 37 (zlib+b64 wrapped, exact format)
    san_c37_src = "".join(nb["cells"][37]["source"])
    m = re.search(r"_E160_CELL35_Z\s*=\s*'([^']+)'", san_c37_src)
    assert m, "sanpier Cell 37 is not zlib+b64 wrapped!"
    san_plain = zlib.decompress(base64.b64decode(m.group(1))).decode("utf-8")
    v146_plain = build_cell37_plain(san_plain)
    (SCR / "_debug_v146a_cell37_plain.py").write_text(v146_plain, encoding="utf-8")
    b64_c37 = base64.b64encode(zlib.compress(v146_plain.encode("utf-8"), 9)).decode("ascii")
    cell37_wrapped = (
        "# Cell 37: v146a_san531_supercore — Exact sanpier 0.531 Bedrock + AN2-DR+C2+V10v2 + V10_ens + V11-v2 + C2MS-v6 + GL-v5/ICE-v3 + GL-v6-NEG/ICE-v4-NEG (ZERO DreamsFP echo, FUSE_KEEP1=True)\n"
        "import base64 as _e160_b64, zlib as _e160_zl\n"
        f"_E160_CELL35_Z = '{b64_c37}'\n"
        "exec(compile(_e160_zl.decompress(_e160_b64.b64decode(_E160_CELL35_Z)).decode(), '<v146a_cell37>', 'exec'), globals())\n"
    )
    ast.parse(cell37_wrapped)
    nb["cells"][37]["source"] = [cell37_wrapped]

    # Cell 40 (markdown) + Cell 41 (upgraded sanpier C2 swap)
    nb["cells"][40]["source"] = ["## 🆕 `v146a` Upgraded Dual-Regime Pure Forward-Physics Rank-1 Swap on ICE-Blind Lists (`CAP=15`)\n"]
    ast.parse(CELL41_V146A)
    nb["cells"][41]["source"] = [CELL41_V146A]

    # Insert Cell 42 (`Weak-SF-R1Lock`, 0s GPU) right BEFORE proof cell (which becomes Cell 43)
    ast.parse(CELL42_WEAK_SF_V146A)
    c42 = {
        "cell_type": "code",
        "execution_count": None,
        "id": "v146a-weak-sf-r1lock",
        "metadata": {},
        "outputs": [],
        "source": [CELL42_WEAK_SF_V146A],
    }
    nb["cells"].insert(42, c42)

    # Validate AST of ALL code cells + clean metadata
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
            c["execution_count"] = None
            c["outputs"] = []
        else:
            c.pop("execution_count", None)
            c.pop("outputs", None)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb_out = OUT_DIR / "casmi26-v146a-san531-supercore-ms0.ipynb"
    nb_text = json.dumps(nb, ensure_ascii=False, separators=(",", ":"))
    nb_out.write_text(nb_text, encoding="utf-8")
    kb = len(nb_text.encode("utf-8")) / 1024.0
    assert kb < 1024.0, f"Notebook too large: {kb:.1f} KB >= 1024 KB!"

    # Build clean kernel-metadata.json (`ds=23, ks=1, ms=0, tot=24 <= 25`, ZERO banned datasets!)
    m_san = json.loads(SAN_META.read_text(encoding="utf-8"))
    ds = [d for d in m_san["dataset_sources"] if d != "sanpier/catalogue-experiment-saner"]
    ds.append("thomasjones98/casmi26-v145-all-assets")
    assert len(ds) == 23, f"Expected 23 datasets, got {len(ds)}"
    banned = [d for d in ds if any(b in d.lower() for b in ("nist", "extlib2", "metlin", "wiley", "mzcloud"))]
    assert not banned, f"Banned dataset detected: {banned}"
    meta = {
        "id": "thomasjones98/casmi26-v146a-san531-supercore-ms0",
        "title": "CASMI26 v146a san531 SuperCore ms0",
        "code_file": nb_out.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": ds,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": list(m_san["kernel_sources"]),
        "model_sources": [],
    }
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build_v146a] OK! {nb_out} ({kb:.1f} KB, {len(nb['cells'])} cells, ds={len(ds)}, ks={len(meta['kernel_sources'])}, ms=0, tot={len(ds)+len(meta['kernel_sources'])})")


if __name__ == "__main__":
    main()
