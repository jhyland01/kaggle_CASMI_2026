#!/usr/bin/env python3
"""Build `v105` Option-A Clean Exact `0.516+` Parity Bedrock Kaggle notebook.

Forensic autopsy of `v96 (0.500)` and `v99 (0.494)` vs `aditya_381 (0.516)` / `exp389 (0.516)` /
`kozykappa (0.517)` revealed 5 exact, fixable discrepancies while keeping 100% Option-A spotless
compliance (ZERO banned datasets, MIT original code, full public contributor attribution):

  1. Cell 26 (`Stage 7 ExtLib`): Removes the overly-restrictive `~isin(_train_ks)` filter that
     accidentally deleted 100,616 / 104,410 (96.4%) of spotless CC-BY/CC0/dl-de MassBank Harmonized
     MS2 spectra (`60 -> 0` Rank-1 TPs & `29 -> 0` Tier-2 TPs on real Enveda timsTOF NPs!).
     Retains strict `~is_casmi_subset`, `ms_type == 'MS2'`, and full `_OPT_A_BAN` regex (drops 18
     CASMI2013 rows in MassBank & 123 forbidden rows in Source A -> 302,868 spotless references).
     Drops Source C (`open_ms2_clean`, 0 TPs at 13.5k) for exact parity with `0.516-0.518` SOTA.
  2. Cell 44 (`casmi26-vt0`): Exact `v66ag / aditya_381 (0.516)` pure `train.parquet` `PS` + stock
     3-ens `FPNet` (`DREAMS_W = 0.00`, fixing `v99`'s `first insert at rank 1: 3 -> 5` / `-0.006` LB
     regression!), replacing ONLY the single banned file (`vt_lp_e1.npy`) with our 100% MIT
     Product+Delta-SMILES `vt_lp_mit_v2.npy` (`W_LP = 0.20`, exact Bayes `log P <= 0.0`, ZERO
     `LP_AFFINE`, `0.9560/0.9781` GroupKFold AUC, `0/100` In-Pool FP, `+0.0956` DM MRR!).
  3. Cell 40 (`NLC`): Exact `aditya_381 / exp389 (0.516)` `w = 1.0, rank1 = False`.
  4. Cell 45 & Cell 49: Cleanly removes untested `v96-vt-congener` / `v97-congener` and removes
     post-`ICE+GL` `c2ms-v91` (which scrambled 100% of lists after `ICE+GL` and unlocked Rank 1 on
     GLACIER-blind adducts!), keeping our strict `[FINAL-AUDIT-V105]` integrity gate.
  5. Cell 47 (`Post-VT Stock ICE+GL H1N1`): Restores exact `aditya_381 / exp389 (0.516)` budgets
     `1500s + 1500s` (up from `v96`'s `1100s + 1100s`) and `8.75h` session guard.
  6. Cell 2 (`NPX_LAM = 0.35`), Cell 14 (100% stock Engine 1), Cell 23 (100% stock D-L1),
     Cell 46 (`Corroborated-Challenger scale=1.35`), Cell 48 (`SDR lam=0.10, blend=0.25`).
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import shutil
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SRC_V96_DIR = SCR / "tj_push_v96"
EXP389_NB = SCR / "pub_dec02_pm/abdulmajid786123__casmi26-exp389-0516-scale160/casmi26-exp389-0516-scale160.ipynb"
V66AG_NB = SCR / "pub_dec02/v66ag/casmi26-v66ag.ipynb"
OUT_V105_DIR = SCR / "tj_push_v105"

BANNED_TOKENS = (
    "extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
)

CELL0_V105_MD = """# CASMI 2026 — Route-2 `v105` Clean Option-A Spotless Parity Bedrock (MIT License)

**Team Molecool bois** (Johnathon Hyland & Thomas Jones) · 100% Competition-Rule Spotless Compliance (**Enveda Host Rules `745072`, `745841`, `750330`**, MIT original code, ZERO banned/proprietary libraries).

### Full Public Contributor Credits & Attribution
We explicitly credit the CASMI 2026 Kaggle community whose open-source components and insights form the upstream foundation of this pipeline:
- **Frozen Engine-1 Backbone, Candidate Pool & Fold-Safe FPNet**: `dmitriigluzdov`, `sanpier` (`casmi-spectrum-model-v1`), `popwenman` (`casmi26-scorer-train-v80`), `bgunshui` (`casmi26-scorer-v2-model`), `ishankarnick` (`casmi-scorer-x1full`, `casmi26-vt0`, `casmi26-vtpid`), `junlaii`, `alexchilton`.
- **Clean External Spectral Libraries & Reranking Stages**: `taeyangg4` (`casmi26-extlib-gnps-full`, `casmi26-fr3to25-clean`), `samartalwar` (`casmi-2026-spectral-library-massbankharmonized`, CC-BY/CC0/dl-de MassBank MS2), `goodpjw2008` & `omerfarukmerey` (`APRIOR`, `UNIQ 1.1`, `E180X`), `zz3t3rn41` (`Tier-2` ExtLib hedge), `kozykappa` (`NPX`, `NLC`), `dennis6886` & `mizeroluckygall` (`Corroborated-Challenger` shortlist reranker), `adityaraj0612` (`exp355`/`exp381` post-VT `ICE+GL` & `SDR`), `abdulmajid786123` (`exp389`), and `ahmedberatozer` (`casmi26-iceberg`, `casmi26-glacier`).

### `v105` Clean Parity Architecture (100% Option-A Spotless, 0 Banned Mounts)
1. **Cells 01–24 & 28–39**: 100% stock verified Engine-1 backbone (`FROZEN_B64`, `Omni-Adduct N-1c`, `D-L1`, `Dual-Mode Mass Sync`, `P5 Tail`, `FR 3-25`, `APRIOR keep1=True`, `UNIQ 1.1`, `NPX lam=0.35`, `NPF`, `E180X`).
2. **Cell 26 (`Stage 7 ExtLib`)**: Full 100% Option-A spotless **Source A (`198,458` clean GNPS)** + **Source B (`104,410` clean CC-BY/CC0/dl-de MassBank Harmonized MS2, `~is_casmi_subset & ms_type=='MS2' & ~_OPT_A_BAN`, exact `precursor_mz` adduct-aware matching)** -> **`302,868`** spotless references (`+60` Rank-1 TPs & `+29` Tier-2 TPs on real Enveda `timsTOF` NPs vs `0` in `v96`, `0.2%` unknown FPR).
3. **Cell 40 (`NLC`)**: Analytical neutral-loss consistency (`w=1.0`, Rank-1 locked; MIT `v96_overlays.run_nlc`).
4. **Cell 44 (`casmi26-vt0`)**: Exact stock 3-ens `FPNet` (`DREAMS_W=0.00`), pure `train.parquet` `PS`, and our 100% MIT Product+Delta-SMILES **`vt_lp_mit_v2.npy`** (`DualTowerDeltaHashResNet`: `0.9560 / 0.9781` GroupKFold OOF AUC, `0.733 / 0.795` within-regioisomer AUC, `W_LP=0.20`, exact Bayes `log P <= 0.0`, ZERO `LP_AFFINE` distortion, `0/100` In-Pool false Rank-1 overwrites, `+0.0956` Dark-Matter MRR).
5. **Cell 46 (`Corroborated-Challenger`)** -> **Cell 47 (`Post-VT Stock ICE+GL H1N1`, full `1500s + 1500s` budgets)** -> **Cell 48 (`SDR`, Ranks 2-25, Rank-1 locked)** -> **Cell 49 (`[FINAL-AUDIT-V105]` integrity gate)**.
"""

CELL45_NOOP = """# ===== Cell 45: Reserved for controlled 1-variable Stage-A/B ablation (clean parity no-op in v105) =====
print('[v105-c45] Clean parity bedrock: congener overlay disabled for pure 0.516+ Option-A parity.', flush=True)
"""

CELL49_AUDIT_ONLY = """# ===== Cell 49: Final Submission Integrity Audit (`v105` Clean Option-A Bedrock) =====
import os as _os49, time as _t49
from pathlib import Path as _P49
import numpy as _np49, pandas as _pd49
from rdkit import Chem as _ChF, RDLogger as _RLF

_RLF.DisableLog('rdApp.*')
_c49_work = _P49(str(globals().get('ROOT', '/kaggle/working')))
_c49_sub = _c49_work / 'submission.csv'
_c49_nb_t0 = float(globals().get('NB_T0', _t49.time()))

assert _c49_sub.is_file(), f'Missing final submission.csv at {_c49_sub}'
_f_df = _pd49.read_csv(_c49_sub, dtype=str, keep_default_na=False)
_n_null = int((_f_df['smiles'].str.strip() == '').sum())
_lens = [len([x for x in s.split(';') if x]) for s in _f_df['smiles']]
_t1_ok = sum(1 for s in _f_df['smiles'] if s and _ChF.MolFromSmiles(s.split(';')[0]) is not None)
print(
    f'[FINAL-AUDIT-V105] submission.csv rows={len(_f_df)} unique_mids={_f_df["molecule_id"].nunique()} '
    f'empty={_n_null} cands(min/med/max)={min(_lens)}/{int(_np49.median(_lens))}/{max(_lens)} '
    f'top1_valid={_t1_ok}/{len(_f_df)} ({100.0*_t1_ok/max(len(_f_df),1):.1f}%) '
    f'session_h={(_t49.time()-_c49_nb_t0)/3600.0:.2f}h',
    flush=True,
)
assert len(_f_df) == _f_df['molecule_id'].nunique() and _n_null == 0 and _t1_ok == len(_f_df), 'Final submission integrity check failed!'
"""


def _src(cell: dict) -> str:
    return "".join(cell["source"])


def _set_src(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def build_clean_cell26_extlib(v96_c26: str) -> str:
    """Restore FULL Option-A spotless MassBank Harmonized MS2 (104,410 rows, NO `~isin(_train_ks)`)
    and drop Source C (`open_ms2_clean`) for exact `0.516-0.518` parity under 100% Option-A compliance.
    """
    src = v96_c26

    # 1. Remove `_train_ks` loading block (not needed when MassBank is full spotless MS2 & Source C is off)
    old_tr_block = """  _train_ks = set()
  _tr_hits = sorted([p for p in glob.glob(inp + '/**/train.parquet', recursive=True) if 'sample_submission' not in p], key=len)
  if _tr_hits:
    try:
      _train_ks = set(pd.read_parquet(_tr_hits[0], columns=['inchikey14'])['inchikey14'].dropna().astype(str).str[:14])
      print(f'[apex-extlib-v96] Loaded {len(_train_ks):,} train.parquet inchikey14s for strict train-disjoint Source B/C filtering', flush=True)
    except Exception as _te:
      print(f'[apex-extlib-v96] train_ks load warning: {_te}', flush=True)
"""
    assert old_tr_block in src, "Missing _train_ks block in v96 Cell 26"
    src = src.replace(old_tr_block, "", 1)

    # 2. Remove `~isin(_train_ks)` truncation on Source B MassBank Harmonized (restoring 104,410 spotless MS2 rows!)
    old_mb_cut = """      if _train_ks and 'inchikey' in mb_df.columns:
        _mb_ok &= mb_df['inchikey'].notna() & (~mb_df['inchikey'].astype(str).str[:14].isin(_train_ks))
      else:
        _mb_ok &= False
      print(f'[apex-extlib-v96] Option-A Source B MassBank kept {int(_mb_ok.sum()):,}/{len(mb_df):,} STRICTLY train-disjoint spotless MS2 rows!', flush=True)"""
    new_mb_cut = (
        "      print(f'[apex-extlib-v105] Option-A Source B MassBank kept {int(_mb_ok.sum()):,}/{len(mb_df):,} "
        "spotless MS2 rows (is_casmi_subset=False, 0 banned)!', flush=True)"
    )
    assert old_mb_cut in src, "Missing MassBank _train_ks cut in v96 Cell 26"
    src = src.replace(old_mb_cut, new_mb_cut, 1)

    # 3. Cleanly remove Source C (`open_ms2_clean`) block so `om_pack = None` and ZERO stray `_train_ks` remain
    c_start = src.index("  # Source C (OUR Option-A MIT open_ms2_clean")
    c_end = src.index("  if not refs and om_pack is None:")
    src = (
        src[:c_start]
        + "  # Source C disabled in v105 clean parity (Source A 198k + Full Spotless MassBank MS2 104.4k only)\n"
        + "  om_pack = None\n\n"
        + src[c_end:]
    )

    assert "_train_ks" not in src, "Stray _train_ks reference left in Cell 26"
    compile(src, "v105_cell26_extlib", "exec")
    return src


def build_clean_cell44_vt0(v66_c31: str, lp_filename: str, w_lp: float) -> str:
    """Exact `v66ag / aditya_381 (0.516)` Cell 31 (`vt_core.py` + `vt_runner.py` + driver),
    replacing ONLY `vt_lp_e1.npy` -> OUR 100% MIT `vt_lp_mit_v2.npy` (`W_LP=w_lp`, ZERO `LP_AFFINE`,
    `DREAMS_W=0.00`, pure `train.parquet` `PS`), plus saving `vt_fpnet_logits.npz` (0s extra GPU).
    """
    src = v66_c31
    old_lp = "'W_LP': 0.25, 'LP': 'vt_lp_e1.npy'"
    new_lp = f"'W_LP': {w_lp}, 'LP': '{lp_filename}'"
    assert old_lp in src, "v66ag VT_CFG LP anchor missing"
    src = src.replace(old_lp, new_lp, 1)
    assert "vt_lp_e1" not in src

    # Save pure stock 3-ens `vt_fpnet_logits.npz` (zero overhead, zero modification to z!)
    tree = ast.parse(src)
    vt_files = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "_VT_FILES":
                    vt_files = ast.literal_eval(node.value)
                    break
    assert vt_files and "vt_runner.py" in vt_files

    vr_old = base64.b64decode(vt_files["vt_runner.py"]).decode("utf-8")
    anchor = "    print(f'logits for {len(tasks)} molecules {time.time()-T0:.0f}s on {dev}', flush=True)"
    assert anchor in vr_old
    dump_only = (
        anchor
        + "\n    if tasks:\n"
        + "        np.savez_compressed(os.path.join(os.path.dirname(OUT), 'vt_fpnet_logits.npz'), "
        + "mids=np.array([str(_t[0]) for _t in tasks]), Z=np.stack([_t[2].astype(np.float16) for _t in tasks]))\n"
        + "        print(f'[vt] saved pure 3-ens vt_fpnet_logits.npz for {len(tasks)} mols', flush=True)"
    )
    vr_new = vr_old.replace(anchor, dump_only, 1)
    compile(vr_new, "vt_runner_v105.py", "exec")
    old_b64 = vt_files["vt_runner.py"]
    new_b64 = base64.b64encode(vr_new.encode("utf-8")).decode("ascii")
    assert old_b64 in src
    src = src.replace(old_b64, new_b64, 1)
    compile(src, "v105_cell44_vt0", "exec")
    return src


def build_clean_cell47_icegl(v96_c47: str) -> str:
    """Restore exact `aditya_381 / exp389 / kozykappa (0.516-0.517)` `1500s + 1500s` budgets & `8.75h` guard."""
    src = v96_c47
    assert "8.60 * 3600" in src and src.count("_fw_budget(1100.0)") == 2
    src = src.replace("8.60 * 3600", "8.75 * 3600", 1)
    src = src.replace("_fw_budget(1100.0)", "_fw_budget(1500.0)")
    compile(src, "v105_cell47_icegl", "exec")
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lp_file", type=str, default="vt_lp_mit_v2.npy")
    ap.add_argument("--w_lp", type=float, default=0.20)
    args = ap.parse_args()

    nb = json.loads((SRC_V96_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    exp389 = json.loads(EXP389_NB.read_text(encoding="utf-8"))
    v66 = json.loads(V66AG_NB.read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 50, f"Expected 50 cells from v96, got {len(cells)}"

    # 1. Cell 0 Markdown header + full credits
    _set_src(cells[0], CELL0_V105_MD)

    # 2. Cell 2 Config: verify exact NPX_LAM = 0.35, APRIOR_KEEP1 = True
    c2 = _src(cells[2])
    assert "NPX_LAM = 0.35" in c2 and "APRIOR_KEEP1 = True" in c2

    # 3. Cell 14: 100% stock `exp389 / aditya_381` Engine-1 cell (no unused DreamsFP precompute!)
    assert _src(exp389["cells"][14]).startswith("BUNDLE = materialise_sources()")
    _set_src(cells[14], _src(exp389["cells"][14]))

    # 4. Cell 23: 100% stock `exp389 / aditya_381` D-L1 cell (no unused congener anchor dump!)
    assert "Stage 6c: N-1c D-L1" in _src(exp389["cells"][23])
    _set_src(cells[23], _src(exp389["cells"][23]))

    # 5. Cell 26: FULL Option-A spotless Source A + Full MassBank Harmonized MS2 (104,410 rows, 0 banned!), NO Source C
    assert "Stage 7: Dual-Band External Spectral Library" in _src(cells[26])
    _set_src(cells[26], build_clean_cell26_extlib(_src(cells[26])))

    # 6. Cell 36 (NPX): restore default 0.35 (Config already passes NPX_LAM=0.35, keep default matched too!)
    c36 = _src(cells[36]).replace("globals().get('NPX_LAM', 0.38)", "globals().get('NPX_LAM', 0.35)")
    _set_src(cells[36], c36)

    # 7. Cell 40 (NLC): exact `aditya_381 / exp389 (0.516)` `w=1.0, rank1=False`
    c40 = _src(cells[40])
    assert "w=0.75," in c40
    _set_src(cells[40], c40.replace("w=0.75,", "w=1.0,", 1))

    # 8. Cell 44 (`vt0`): exact stock 3-ens FPNet (`DREAMS_W=0.0`), pure train PS, OUR MIT `vt_lp_mit_v2.npy`
    assert "VIRTUAL NATURAL-PRODUCT TIER" in _src(cells[44])
    assert "VIRTUAL NATURAL-PRODUCT TIER" in _src(v66["cells"][31])
    _set_src(cells[44], build_clean_cell44_vt0(_src(v66["cells"][31]), args.lp_file, args.w_lp))

    # 9. Cell 45: clean parity no-op
    _set_src(cells[45], CELL45_NOOP)

    # 10. Cell 46 (`Corroborated-Challenger scale=1.35`): keep exact `aditya_381 (0.516)`
    assert "run_corrob" in _src(cells[46]) and "scale=1.35" in _src(cells[46])

    # 11. Cell 47 (`Post-VT ICE+GL H1N1`): restore exact `1500s + 1500s` & `8.75h` guard
    assert "Forward MS/MS Isomer Fusion v2" in _src(cells[47])
    _set_src(cells[47], build_clean_cell47_icegl(_src(cells[47])))

    # 12. Cell 48 (`SDR`): keep exact `aditya_381 (0.516)` (`lam=0.10, blend=0.25, max_shift=3`)
    assert "run_sdr" in _src(cells[48])

    # 13. Cell 49: Final Submission Integrity Audit ONLY (NO post-ICE+GL `c2ms-v91`!)
    _set_src(cells[49], CELL49_AUDIT_ONLY)

    # Compile-check EVERY SINGLE CODE CELL!
    n_code = 0
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") == "code":
            compile(_src(cell), f"v105_cell_{idx:02d}", "exec")
            n_code += 1

    if OUT_V105_DIR.exists():
        shutil.rmtree(OUT_V105_DIR)
    OUT_V105_DIR.mkdir(parents=True)
    out_nb = OUT_V105_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    # Minimal, 100% Option-A spotless dataset mounts (exact aditya_381/exp389 minus vtlp & catalogue-experiment-saner,
    # plus ONLY our two MIT datasets: casmi26-vtlp-mit-v2 + casmi26-v96-overlays!)
    meta = json.loads((SRC_V96_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta["dataset_sources"] = [
        "samartalwar/casmi-2026-spectral-library-massbankharmonized",
        "sanpier/casmi-spectrum-model-v1",
        "taeyangg4/casmi26-extlib-gnps-full",
        "dmitriigluzdov/casmi26-fold-safe-fpnet",
        "taeyangg4/casmi26-fr3to25-clean",
        "dmitriigluzdov/casmi26-natural-product-knowledge-table",
        "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
        "dmitriigluzdov/casmi26-pubchem-popularity-prior",
        "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
        "bgunshui/casmi26-scorer-v2-model",
        "ishankarnick/casmi-scorer-x1full",
        "ishankarnick/casmi26-vt0",
        "ishankarnick/casmi26-vtpid",
        "ahmedberatozer/casmi26-glacier",
        "ahmedberatozer/casmi26-iceberg",
        "metric/rdkit-2026-3-3-wheel",
        "thomasjones98/casmi26-vtlp-mit-v2",
        "thomasjones98/casmi26-v96-overlays",
    ]
    meta["kernel_sources"] = ["popwenman/casmi26-scorer-train-v80"]
    meta["model_sources"] = []

    for k in ("dataset_sources", "kernel_sources", "model_sources"):
        for s in meta.get(k, []):
            for bt in BANNED_TOKENS:
                assert bt not in s.lower(), f"BANNED TOKEN {bt} in {k}: {s}"
    (OUT_V105_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    sz_kb = out_nb.stat().st_size / 1024.0
    assert sz_kb < 1020.0, f"Notebook too large: {sz_kb:.1f} KB"
    print(
        f"BUILT v105 CLEANLY: {out_nb}\n"
        f"  cells={len(cells)}, code_compiled={n_code}, size={sz_kb:.1f} KB (< 1020 KB)\n"
        f"  ExtLib: Source A (198k GNPS) + FULL Spotless MassBank MS2 (104.4k, NO ~isin(_train_ks)), NO Source C\n"
        f"  vt0: stock 3-ens FPNet (DREAMS_W=0.0), pure train PS, MIT {args.lp_file} (W_LP={args.w_lp}, 0 LP_AFFINE)\n"
        f"  Post-VT: Corrob (1.35) -> ICE+GL H1N1 (1500s+1500s) -> SDR (0.10/0.25) -> FINAL-AUDIT-V105 (NO C2MS-v3!)\n"
        f"  mounts: ds={len(meta['dataset_sources'])}, ks={len(meta['kernel_sources'])}, ms={len(meta['model_sources'])}, banned=0"
    )


if __name__ == "__main__":
    main()
