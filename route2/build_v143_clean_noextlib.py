#!/usr/bin/env python3
"""Build 100% Clean, Salt-Free Day-4 Gold-to-`#1` Flagships `v143a`, `v143b`, `v143c` (`ms = 0`, `ds = 22`, `TOT = 24`!).

CRITICAL RCA FIX (from `v138b` `0.513` LB forensic autopsy):
  - Completely REMOVES `ccbync_novel_extlib_2026.npz` (`ccbync_extlib_match_helper.py`) from Cell 39/40!
    Forensic autopsy proved `43.8%` (`1,187/2,709`) of that NPZ were un-desalted `.Cl`/`.Na+`/`Mg`/`[O-]` salts
    of `train.parquet` molecules (`1,167/2,709`), causing `0%` TP / `100%` FP (`9/150 = 6.0%` Rank-1 overwrites
    on `valNP150` at `cos=0.94–1.00`, `0/16` TP on 500 `train.parquet` mols -> `-0.025` to `-0.030` pure R1 loss!).
  - Retains ONLY the verified, zero-leakage, high-precision components:
    * **`v143a` (Clean Gold Anchor)**: `DECA-10P` Dual-Polarity (`GL-v5 + ICE-v3 + Dual-T4 GL-v6-NEG || ICE-v4-NEG`
      raw-blend `0.78/0.22` + `C2MS-v6` + `4-Arm ICPhys-v4` + `2-Arm DreaMS-v2` + `DreamsFP-D2` + `V10` + `V11`)
      + `4-Arch Consensus FCLC` (`95.5%` prec) + Post-STRAT `7/6/5-Arch ICE-Blind Swap` (`cap=15`, `lib_guard=0.825`,
      VT R1 shielded) — ZERO `.Cl`-salt ExtLib, ZERO Tail Union!
    * **`v143b` (`#1` Clean Flagship)**: `v143a` + Sequential Pre-STRAT `FROZEN c41 (GL-v5 + ICE-v3)`
      + **`VT-DECA`** (`+39.5%` rel DM-200 `VT_MRR`, `16x` GPU fix `35.1s`!)
      + **`AN2-DR+C2`** (`0.10*lgb + 1.00*DR + 1.00*C2MS-v6`, `+71.3%` rel DM-200 / `+51.1%` rel valNP150, `3.7s` GPU!)
      + **Post-STRAT `Max25`-Gated `Weak` `AN2-DR+C2 @R2`** (`2,100:1` adversarial DM/InP ratio, R1 100% locked!)
      — ZERO `.Cl`-salt ExtLib, ZERO Tail Union!
    * **`v143c` (`#1` Full Stack + *De Novo*)**: `v143b` + **`Max25`-Gated `0s`-GPU *De Novo* `EXP E`**
      (`ref=max25`: `20.8:1` on `weak @R3` locking R1..R2, `46.9:1` on `nonweak @R5` locking R1..R4, 3/3 folds up!)
      — ZERO `.Cl`-salt ExtLib, ZERO Tail Union!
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

from route2.build_v138_deca10p_ms0 import (
    PRIVATE_V138_DS,
    SRC_BASE,
    build_v138_cell36_code,
    patch_cell17_nist_hardening,
)
from route2.build_v139c_clean_prestrat import patch_cell6_frozen_prestrat_only
from route2.build_v141_an2_expe_super import build_v141_cell35_vt_deca_shared_z
from route2.build_v142_an2_drc2_super import (
    build_v142_cell37_an2_drc2,
    build_v142_cell40b_weak_an2_drc2,
    build_v142b_cell41_max25_expe,
)


def build_v143_cell_swap_only(
    min_margin_7: float = 0.25,
    min_margin_6: float = 0.30,
    min_margin_5: float = 0.35,
    cap: int = 15,
    lib_guard: float = 0.825,
    audit_tag: str = "FINAL-AUDIT-V143A-SWAP-NOEXTLIB",
) -> str:
    """Post-STRAT `7/6/5-Arch Unanimous ICE-Blind Rank-1 Swap` ONLY — `ccbync_novel_extlib_2026.npz` 100% REMOVED!"""
    code = f"""# ===== Cell Swap-Only (v143): Post-STRAT 7/6/5-Arch ICE-Blind Swap (0.01s; salt-extlib matcher 100% REMOVED!) =====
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
    _ICN39 = _S39.get('ice_neg') or {{}}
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
            continue
        _zg = _zmap(_L, _GLN39.get(_mid) or {{}})
        _zi = _zmap(_L, _ICN39.get(_mid) or {{}})
        if _lead in _zg:
            _Zs.append(_zg)
        if _lead in _zi:
            _Zs.append(_zi)
        _n_arch = len(_Zs)
        _thr = {min_margin_7:.4f} if _n_arch >= 7 else ({min_margin_6:.4f} if _n_arch == 6 else {min_margin_5:.4f})

        _kl = _taut_k14(_lead)
        _best_c, _best_m, _best_mean = None, -1e9, -1e9
        for _c in _same:
            if not all(_c in z for z in _Zs):
                continue
            _kc = _taut_k14(_c)
            if _kl and _kc and _kl == _kc:
                continue
            _ds = [z[_c] - z[_lead] for z in _Zs]
            _mm = min(_ds)
            if _mm >= _thr:
                _mn = sum(_ds) / len(_ds)
                if (_mm, _mn) > (_best_m, _best_mean):
                    _best_c, _best_m, _best_mean = _c, _mm, _mn
        if _best_c is not None:
            _st39[f'eligible_{{len(_Zs)}}arch'] += 1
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
        _cur39 = _sub39.assign(smiles=_out_col)
        _c39sh.copyfile(_sub_p39, '/kaggle/working/submission_pre_v143_swap.csv')
        _tmp39 = _sub_p39 + '.v143_swap.tmp'
        _cur39.to_csv(_tmp39, index=False)
        assert _c39pd.read_csv(_tmp39, dtype=str, keep_default_na=False).equals(_cur39)
        _c39o.replace(_tmp39, _sub_p39)

    _aud39 = dict(
        tag='{audit_tag}',
        extlib_removed=True,
        is_rerun=_is_rr_39,
        state_ok=bool(_S39),
        n_scored_models={{k: len(_S39.get(k) or {{}}) for k in ('v10', 'v11', 'c2', 'icp', 'dreams', 'gl_neg', 'ice_neg')}},
        margins=({min_margin_7:.2f}, {min_margin_6:.2f}, {min_margin_5:.2f}),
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
        assert _aud39['state_ok'] and all(_aud39['n_scored_models'][k] >= 1 for k in ('v10', 'v11', 'c2', 'icp', 'dreams', 'gl_neg', 'ice_neg')), f'v143 swap smoke fail: {{_aud39}}'
except Exception as _e39:
    import os as _os39_e, traceback as _tb39
    _tb39.print_exc()
    print(f'[v143_swap] fallback unchanged: {{type(_e39).__name__}}: {{str(_e39)[:200]}}', flush=True)
    if not (bool(_os39_e.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""
    ast.parse(code)
    return code


def build_variant(
    variant: str,
    user: str,
    slug: str,
    title: str,
    out_dir: Path,
    with_prestrat: bool = False,
    with_vt_deca: bool = False,
    with_an2_drc2: bool = False,
    with_weak_an2: bool = False,
    with_expe: bool = False,
) -> Path:
    nb = json.loads((SRC_BASE / "casmi26-6-scorer-fusion-analog-neighbours-12.ipynb").read_text(encoding="utf-8"))
    src_meta = json.loads((SRC_BASE / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb.get("metadata", {}).pop("kaggle", None)

    parts = ["DECA-10P DualPol", "4-Arch FCLC", "7/6/5-Arch Swap (NO salt ExtLib!)"]
    if with_prestrat: parts.append("Pre-STRAT GL-v5+ICE-v3")
    if with_vt_deca: parts.append("VT-DECA (GPU fixed)")
    if with_an2_drc2: parts.append("AN2-DR+C2")
    if with_weak_an2: parts.append("Weak Max25 AN2 @R2")
    if with_expe: parts.append("Max25 De Novo EXP E")

    nb["cells"][0]["source"] = (
        f"# CASMI 2026 · Team Molecool bois (`{variant}`) — " + " + ".join(parts) + "\n\n"
        f"100% Enveda Host Compliant (2026-12-06 Rule: ZERO NIST / ZERO CASMI / ZERO proprietary data; `{PRIVATE_V138_DS}`, `ms=0, ds=22, TOT=24`, Cell 17 119-row NIST filter active; salt-extlib matcher 100% REMOVED!).\n"
        "\nCredits: José Pedro Solano, dennis6886, omerfarukmerey, koushikrudra, kozykappa, yunlong, jiyuhao1213, jnliang, Saner Turhaner, n10705013, guiwuer, rishabhbafnaiiitd, panyizhouhahaha, hukumjailer, adityaraj0612, ahmedberatozer, ishankarnick, dmitriigluzdov, taeyangg4, samartalwar, bgunshui, popwenman, alexchilton, Pluskal Lab (DreaMS/MassSpecGym/MSnLib), MassBank, MS-DIAL, GNPS2.\n"
    ).splitlines(keepends=True)

    if with_prestrat:
        nb["cells"][6]["source"] = patch_cell6_frozen_prestrat_only("".join(nb["cells"][6]["source"])).splitlines(keepends=True)

    # Cell 17: 119-row NIST compliance hardening
    nb["cells"][17]["source"] = patch_cell17_nist_hardening("".join(nb["cells"][17]["source"])).splitlines(keepends=True)
    assert "TOP_NEIGHBOURS = 12" in "".join(nb["cells"][32]["source"])

    # Replace Cell 36 BEFORE any inserts
    if with_an2_drc2:
        c36_code = build_v142_cell37_an2_drc2(w_lgb=0.10, w_dr=1.00, w_c2=1.00)
        c36_hdr = f"# Cell 37: {variant} AN2-DR+C2 + DECA-10P Dual-Polarity + 4-Arch FCLC\n"
    else:
        c36_code = build_v138_cell36_code(enable_4flc=True, w_v2=0.85, use_ice_v3=True)
        c36_hdr = f"# Cell 36: {variant} Clean DECA-10P Dual-Polarity + 4-Arch FCLC\n"
    z_c36 = base64.b64encode(zlib.compress(c36_code.encode("utf-8"), 9)).decode("ascii")
    nb["cells"][36]["source"] = (
        c36_hdr
        + "import base64 as _b64, zlib as _zl\n"
        + f"exec(compile(_zl.decompress(_b64.b64decode('{z_c36}')).decode('utf-8'), 'cell36_{variant}', 'exec'), globals())\n"
    ).splitlines(keepends=True)

    shift = 0
    if with_vt_deca:
        c35_code = build_v141_cell35_vt_deca_shared_z()
        nb["cells"].insert(35, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c35_code.splitlines(keepends=True)})
        shift += 1

    # Insert Swap-Only (ZERO ccbync_novel_extlib!) right after STRAT (index 39 + shift)
    insert_pos = 39 + shift
    c_swap = build_v143_cell_swap_only(
        min_margin_7=0.25, min_margin_6=0.30, min_margin_5=0.35, cap=15, lib_guard=0.825,
        audit_tag=f"FINAL-AUDIT-{variant.upper()}-SWAP-NOEXTLIB",
    )
    nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c_swap.splitlines(keepends=True)})
    insert_pos += 1

    if with_weak_an2:
        c_wa = build_v142_cell40b_weak_an2_drc2(
            w_lgb=0.10, w_dr=1.00, w_c2=1.00, lgb_min=-1.5, z_thr=0.25,
            audit_tag=f"FINAL-AUDIT-{variant.upper()}-WEAK-AN2-DRC2",
        )
        nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c_wa.splitlines(keepends=True)})
        insert_pos += 1

    if with_expe:
        c_ex = build_v142b_cell41_max25_expe(
            z_thr_weak=0.25, z_thr_nonweak=0.00, budget_s=600.0,
            audit_tag=f"FINAL-AUDIT-{variant.upper()}-MAX25-EXPE",
        )
        nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c_ex.splitlines(keepends=True)})
        insert_pos += 1

    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    # Strict global check: ZERO ccbync_novel_extlib anywhere in the notebook!
    full_txt = json.dumps(nb)
    assert "ccbync_novel_extlib" not in full_txt and "ccbync_extlib_match_helper" not in full_txt, "Extlib bomb still present!"
    assert "dreams_r1lock_tail_helper" not in full_txt, "Tail helper present in clean build!"

    drop_ds = {"jnliang/casmi26-scorer-v9-fwdfrag", "jnliang/casmi26-scorer-v7-crossphys", "jnliang/casmi26-scorer-v7-xinst", "sanpier/catalogue-experiment-saner"}
    ds = [d for d in src_meta["dataset_sources"] if d not in drop_ds]
    for add_d in ("n10705013/casmi26-align-train-inputs-1014", "n10705013/casmi26-align-weights-1011", PRIVATE_V138_DS):
        if add_d not in ds:
            ds.append(add_d)
    assert len(ds) <= 22

    out_dir.mkdir(parents=True, exist_ok=True)
    for old_nb in out_dir.glob("*.ipynb"):
        old_nb.unlink()
    nb_path = out_dir / f"{slug}.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta = {
        "id": f"{user}/{slug}", "title": title, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": sorted(ds), "kernel_sources": src_meta.get("kernel_sources", []),
        "competition_sources": src_meta.get("competition_sources", []), "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    sz_kb = nb_path.stat().st_size / 1024.0
    tot = len(ds) + len(meta["kernel_sources"]) + len(meta["competition_sources"])
    assert sz_kb < 1024.0 and tot <= 25 and "kaggle" not in nb.get("metadata", {})
    n_code = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            s = "".join(cell["source"])
            if s.strip() and not s.lstrip().startswith(("!", "%")):
                ast.parse(s)
                n_code += 1
    print(f"BUILT CLEAN [{variant:6s}]: {meta['id']:45s} | cells={len(nb['cells'])} ({n_code} code, 0 AST) | {sz_kb:.1f}KB | ms=0 ds={len(ds)} tot={tot} | NO_EXTLIB=OK")
    return nb_path


def main():
    build_variant(
        "v143a", "johnnyhyland", "casmi26-v143a-clean-gold-ms0", "CASMI26 v143a Clean Gold ms0",
        SCR / "jh_push_v143a_clean_gold_ms0",
        with_prestrat=False, with_vt_deca=False, with_an2_drc2=False, with_weak_an2=False, with_expe=False,
    )
    build_variant(
        "v143b", "johnnyhyland", "casmi26-v143b-vt-an2drc2-ms0", "CASMI26 v143b VT AN2DRC2 ms0",
        SCR / "jh_push_v143b_vt_an2drc2_ms0",
        with_prestrat=True, with_vt_deca=True, with_an2_drc2=True, with_weak_an2=True, with_expe=False,
    )
    build_variant(
        "v143c", "thomasjones98", "casmi26-v143c-full-expe-ms0", "CASMI26 v143c Full EXPE ms0",
        SCR / "tj_push_v143c_full_expe_ms0",
        with_prestrat=True, with_vt_deca=True, with_an2_drc2=True, with_weak_an2=True, with_expe=True,
    )


if __name__ == "__main__":
    main()
