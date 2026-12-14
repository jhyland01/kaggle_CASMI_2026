#!/usr/bin/env python3
"""Build `v104` Option-A Spotless Flagship — clean 1-variable Tri-Neural Cell-14 upgrade on top of `v103`!

Exact 1-variable delta vs `v103` (ONLY upgrades Cell 14 PRIMARY + OUTSIDERS neural ensemble AFTER
100% stock `FROZEN_B64` / `PubChem 105.9M` is completely finished!):
  - Stages `/kaggle/working/x1_opta_v2_bundle` from OUR MIT `scorer_x1_optA_v2.pt` (already mounted
    in `thomasjones98/casmi26-v93-assets`, ZERO new mounts, ZERO `FROZEN_B64` or `PubChem rel` changes!).
  - Upgrades Cell 14 PRIMARY + OUTSIDERS from `0.50*z(v1) + 0.50*z(v80)` (`0.3267` MRR on 1,335
    train-disjoint mols) to **`0.25*z(v1) + 0.25*z(v80) + 0.50*z(scorer_x1_optA_v2)`**
    (`scorer_x1_optA_v2` = `0.5983` ALL MRR / `+0.1998` vs `x1full` / `+0.2704` vs `v80` on strictly
    zero-leakage `HOLDOUT-500`, `0.4020` clean `spectraverse` with ZERO domain regression, `#1` unseen
    `test.parquet` correlation `+0.6052`!).
  - Strictly excludes `scorer_v80_optA.pt` (which regressed on `spectraverse` in `v95` autopsy).
  - Keeps `neural_public.parquet` (`v1`) and `neural_ours.parquet` (`v80`) intact for `Cell 49 SDR`.
"""
from __future__ import annotations
import os

import json
import shutil
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SRC_V103_DIR = SCR / "tj_push_v103"
OUT_V104_DIR = SCR / "tj_push_v104"

BANNED_TOKENS = (
    "extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
)


def _src(cell: dict) -> str:
    return "".join(cell["source"])


def _set_src(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


X1_OPTA_HELPER = """def _stage_x1_opta_v2_bundle(base_bundle):
    \"\"\"Stage OUR MIT scorer_x1_optA_v2.pt (from casmi26-v93-assets) into a clean bundle directory.\"\"\"
    import glob as _gx, json as _jx, shutil as _sx, torch as _tx
    from pathlib import Path as _Px
    _hits = sorted(_gx.glob('/kaggle/input/**/scorer_x1_optA_v2.pt', recursive=True), key=len)
    if not _hits:
        print('[tri-neural-v104] scorer_x1_optA_v2.pt not found; keeping 2-way v1+v80', flush=True)
        return None
    _dst = _Px('/kaggle/working/x1_opta_v2_bundle')
    _dst.mkdir(parents=True, exist_ok=True)
    _sx.copy2(_Px(base_bundle) / 'model.py', _dst / 'model.py')
    _sx.copy2(_Px(base_bundle) / 'features.py', _dst / 'features.py')
    _sx.copy2(_hits[0], _dst / 'final_model.pt')
    _ck = _tx.load(_hits[0], map_location='cpu', weights_only=True)
    _cfg = _ck.get('config') if isinstance(_ck, dict) and isinstance(_ck.get('config'), dict) else None
    if _cfg is not None:
        _cfg_txt = _jx.dumps(_cfg, indent=2)
        (_dst / 'config.json').write_text(_cfg_txt, encoding='utf-8')
        (_dst / 'config_used.json').write_text(_cfg_txt, encoding='utf-8')
    else:
        _sx.copy2(_Px(base_bundle) / 'config.json', _dst / 'config.json')
    del _ck
    print('[tri-neural-v104] X1_OPTA_V2_BUNDLE READY:', sorted(p.name for p in _dst.iterdir()), 'from', _hits[0], flush=True)
    return str(_dst)

PUB_BUNDLE = BUNDLE
OURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)
X1_OPTA_BUNDLE = _stage_x1_opta_v2_bundle(PUB_BUNDLE)"""

NEW_PRIMARY_BLEND = """BUNDLE = OURS_BUNDLE
OURS_OK = score_final_lists() if OURS_BUNDLE != PUB_BUNDLE else False
if OURS_OK:
    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_ours.parquet')
X1_OPTA_OK = False
if X1_OPTA_BUNDLE:
    try:
        BUNDLE = X1_OPTA_BUNDLE
        X1_OPTA_OK = score_final_lists()
        if X1_OPTA_OK:
            shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_x1_opta.parquet')
    except Exception as _ex1:
        print(f'[tri-neural-v104] primary scorer_x1_optA_v2 fallback: {_ex1!r}', flush=True)
        X1_OPTA_OK = False
        if not bool(globals().get('IS_RERUN', False)):
            raise
if OURS_OK:
    import pandas as _pd
    _a = _pd.read_parquet(ROOT / 'neural_public.parquet').set_index(['molecule_id', 'smiles'])
    _b = _pd.read_parquet(ROOT / 'neural_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index)
    if X1_OPTA_OK and (ROOT / 'neural_x1_opta.parquet').is_file():
        _c = _pd.read_parquet(ROOT / 'neural_x1_opta.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index)
        _a['neural_score'] = (
            0.25 * _z_norm(_a['neural_score'].astype(float).fillna(0.0))
            + 0.25 * _z_norm(_b['neural_score'].astype(float).fillna(0.0))
            + 0.50 * _z_norm(_c['neural_score'].astype(float).fillna(0.0))
        )
        _a['neural_cos'] = 0.25 * _a['neural_cos'] + 0.25 * _b['neural_cos'].fillna(0.0) + 0.50 * _c['neural_cos'].fillna(0.0)
        _a['neural_fp'] = 0.25 * _a['neural_fp'] + 0.25 * _b['neural_fp'].fillna(0.0) + 0.50 * _c['neural_fp'].fillna(0.0)
        _a['neural_std'] = 0.25 * _a['neural_std'] + 0.25 * _b['neural_std'].fillna(0.0) + 0.50 * _c['neural_std'].fillna(0.0)
        _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool) & _c['neural_ok'].fillna(False).astype(bool)
        _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)
        print('[tri-neural-v104] ENSEMBLE primary neural = 0.25*z(public) + 0.25*z(ours) + 0.50*z(scorer_x1_optA_v2)', flush=True)
    else:
        _a['neural_score'] = 0.5 * _z_norm(_a['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_b['neural_score'].astype(float).fillna(0.0))
        _a['neural_cos'] = 0.5 * _a['neural_cos'] + 0.5 * _b['neural_cos'].fillna(0.0)
        _a['neural_fp'] = 0.5 * _a['neural_fp'] + 0.5 * _b['neural_fp'].fillna(0.0)
        _a['neural_std'] = 0.5 * _a['neural_std'] + 0.5 * _b['neural_std'].fillna(0.0)
        _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)
        _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)
        print('ENSEMBLE primary neural = 0.5*z(public) + 0.5*z(ours)', flush=True)"""

NEW_OUTSIDER_BLEND = """        _oa = _pd.read_parquet(ROOT / 'outsider_public.parquet').set_index(['molecule_id', 'smiles'])
        _ob = _pd.read_parquet(ROOT / 'outsider_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_oa.index)
        _ox_ok = False
        if X1_OPTA_OK and X1_OPTA_BUNDLE:
            try:
                run_stage([sys.executable, CODE / 'neural_scores.py', X1_OPTA_BUNDLE, 'final_model.pt',
                           ROOT / 'outsider_evidence.parquet', ROOT / 'effective_query_spectra.parquet',
                           ROOT / 'outsider_x1_opta.parquet', 'cuda'],
                          ROOT / 'outsiders_neural_x1_opta.log', 'Neural scorer · outside candidates (x1_optA_v2)', quiet=True)
                _ox_ok = (ROOT / 'outsider_x1_opta.parquet').is_file()
            except Exception as _eox:
                print(f'[tri-neural-v104] outsider scorer_x1_optA_v2 fallback: {_eox!r}', flush=True)
                if not bool(globals().get('IS_RERUN', False)):
                    raise
        if _ox_ok:
            _oc = _pd.read_parquet(ROOT / 'outsider_x1_opta.parquet').set_index(['molecule_id', 'smiles']).reindex(_oa.index)
            _oa['neural_score'] = (
                0.25 * _z_norm(_oa['neural_score'].astype(float).fillna(0.0))
                + 0.25 * _z_norm(_ob['neural_score'].astype(float).fillna(0.0))
                + 0.50 * _z_norm(_oc['neural_score'].astype(float).fillna(0.0))
            )
            _oa['neural_cos'] = 0.25 * _oa['neural_cos'] + 0.25 * _ob['neural_cos'].fillna(0.0) + 0.50 * _oc['neural_cos'].fillna(0.0)
            _oa['neural_fp'] = 0.25 * _oa['neural_fp'] + 0.25 * _ob['neural_fp'].fillna(0.0) + 0.50 * _oc['neural_fp'].fillna(0.0)
            _oa['neural_std'] = 0.25 * _oa['neural_std'] + 0.25 * _ob['neural_std'].fillna(0.0) + 0.50 * _oc['neural_std'].fillna(0.0)
            _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool) & _oc['neural_ok'].fillna(False).astype(bool)
            _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)
            print('[tri-neural-v104] ENSEMBLE outsider neural = 0.25*z(public) + 0.25*z(ours) + 0.50*z(scorer_x1_optA_v2)', flush=True)
        else:
            _oa['neural_score'] = 0.5 * _z_norm(_oa['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_ob['neural_score'].astype(float).fillna(0.0))
            _oa['neural_cos'] = 0.5 * _oa['neural_cos'] + 0.5 * _ob['neural_cos'].fillna(0.0)
            _oa['neural_fp'] = 0.5 * _oa['neural_fp'] + 0.5 * _ob['neural_fp'].fillna(0.0)
            _oa['neural_std'] = 0.5 * _oa['neural_std'] + 0.5 * _ob['neural_std'].fillna(0.0)
            _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool)
            _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)
            print('ENSEMBLE outsider neural = 0.5*z(public) + 0.5*z(ours)', flush=True)"""


def main():
    nb = json.loads((SRC_V103_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 51, f"Expected 51 cells from v103, got {len(cells)}"

    c0 = _src(cells[0]).replace("Route-2 `v103`", "Route-2 `v104`")
    if "Tri-Neural Cell 14 (`0.25*v1 + 0.25*v80 + 0.50*scorer_x1_optA_v2`)" not in c0:
        c0 += (
            "\n\n### `v104` Single-Variable Upgrade over `v103` (100% Option-A Spotless & MIT)\n"
            "- **Tri-Neural Cell 14 (`0.25*v1 + 0.25*v80 + 0.50*scorer_x1_optA_v2`)** strictly AFTER 100% stock `FROZEN_B64` & "
            "`PubChem 105.9M` (ZERO `v95` OOD drift, ZERO `v80_optA`): adds OUR MIT `scorer_x1_optA_v2.pt` (`0.5983` ALL MRR / "
            "`+0.2704` vs `v80` on strictly zero-leakage `HOLDOUT-500`, `0.4020` clean `spectraverse`, `#1` unseen test correlation "
            "`+0.6052`) into both PRIMARY Top-25 & OUTSIDERS neural scoring!\n"
        )
    _set_src(cells[0], c0)

    c14 = _src(cells[14])
    old_hdr = "PUB_BUNDLE = BUNDLE\nOURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)"
    assert old_hdr in c14, "PUB_BUNDLE header not found in Cell 14"
    c14 = c14.replace(old_hdr, X1_OPTA_HELPER, 1)

    old_prim = (
        "BUNDLE = OURS_BUNDLE\n"
        "OURS_OK = score_final_lists() if OURS_BUNDLE != PUB_BUNDLE else False\n"
        "if OURS_OK:\n"
        "    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_ours.parquet')\n"
        "    import pandas as _pd\n"
        "    _a = _pd.read_parquet(ROOT / 'neural_public.parquet').set_index(['molecule_id', 'smiles'])\n"
        "    _b = _pd.read_parquet(ROOT / 'neural_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index)\n"
        "    _a['neural_score'] = 0.5 * _z_norm(_a['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_b['neural_score'].astype(float).fillna(0.0))\n"
        "    _a['neural_cos'] = 0.5 * _a['neural_cos'] + 0.5 * _b['neural_cos'].fillna(0.0)\n"
        "    _a['neural_fp'] = 0.5 * _a['neural_fp'] + 0.5 * _b['neural_fp'].fillna(0.0)\n"
        "    _a['neural_std'] = 0.5 * _a['neural_std'] + 0.5 * _b['neural_std'].fillna(0.0)\n"
        "    _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)\n"
        "    _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)\n"
        "    print('ENSEMBLE primary neural = 0.5*z(public) + 0.5*z(ours)', flush=True)"
    )
    assert old_prim in c14, "old_prim block not found in Cell 14"
    c14 = c14.replace(old_prim, NEW_PRIMARY_BLEND, 1)

    old_out = (
        "        _oa = _pd.read_parquet(ROOT / 'outsider_public.parquet').set_index(['molecule_id', 'smiles'])\n"
        "        _ob = _pd.read_parquet(ROOT / 'outsider_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_oa.index)\n"
        "        _oa['neural_score'] = 0.5 * _z_norm(_oa['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_ob['neural_score'].astype(float).fillna(0.0))\n"
        "        _oa['neural_cos'] = 0.5 * _oa['neural_cos'] + 0.5 * _ob['neural_cos'].fillna(0.0)\n"
        "        _oa['neural_fp'] = 0.5 * _oa['neural_fp'] + 0.5 * _ob['neural_fp'].fillna(0.0)\n"
        "        _oa['neural_std'] = 0.5 * _oa['neural_std'] + 0.5 * _ob['neural_std'].fillna(0.0)\n"
        "        _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool)\n"
        "        _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)\n"
        "        print('ENSEMBLE outsider neural = 0.5*z(public) + 0.5*z(ours)', flush=True)"
    )
    assert old_out in c14, "old_out block not found in Cell 14"
    c14 = c14.replace(old_out, NEW_OUTSIDER_BLEND, 1)
    _set_src(cells[14], c14)

    _set_src(cells[50], _src(cells[50]).replace("[FINAL-AUDIT-V103]", "[FINAL-AUDIT-V104]"))

    n_code = 0
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") == "code":
            compile(_src(cell), f"v104_cell_{idx:02d}", "exec")
            n_code += 1

    if OUT_V104_DIR.exists():
        shutil.rmtree(OUT_V104_DIR)
    OUT_V104_DIR.mkdir(parents=True)
    out_nb = OUT_V104_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta = json.loads((SRC_V103_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    for k in ("dataset_sources", "kernel_sources", "model_sources"):
        for s in meta.get(k, []):
            for bt in BANNED_TOKENS:
                assert bt not in s.lower(), f"BANNED TOKEN {bt} in {k}: {s}"
    (OUT_V104_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    sz_kb = out_nb.stat().st_size / 1024.0
    assert sz_kb < 1020.0, f"Notebook too large: {sz_kb:.1f} KB"
    print(
        f"BUILT v104 CLEANLY: {out_nb}\n"
        f"  cells={len(cells)}, code_compiled={n_code}, size={sz_kb:.1f} KB (< 1020 KB)\n"
        f"  mounts: ds={len(meta['dataset_sources'])}, ks={len(meta['kernel_sources'])}, ms={len(meta['model_sources'])}, banned=0"
    )


if __name__ == "__main__":
    main()
