"""Build `v91` — 100% Option-A Spotless Flagship Notebook on Kaggle (`thomasjones98/casmi-2026-route-2-hybrid-ladder`).

Upgrades over `v90` & public `0.512`:
  0. 0.512 Option-A Spotless Bedrock (`pub_0512_ishan` / `junlaii v35` / `goodpjw2008` / `kozykappa` / `ishankarnick`):
     Dual-Neural (`v1 + v80`), `N-1c` + `Stage 6c N-1c D-L1`, `Dual-Mode Consensus Mass Sync`,
     `Adduct-Aware ExtLib`, `P5 Tail -> FR 3-25`, `APRIOR`, `UNIQ 1.1`, `NPX`, `NPF`, `E180X`,
     `vt0` + `casmi26-vtpid` Parent-Spectrum Evidence.
     ZERO `nakhun/casmi26-extlib2`, ZERO `ishankarnick/casmi26-vtlp`, ZERO `sanpier/catalogue-experiment-saner`,
     ZERO NIST/CASMI/METLIN/Wiley/mzCloud/HMDB/Metabolon/SCIEX/DEREPLICATOR.
  1. ExtLib 993,188 Spotless MS2 Spectra:
     - Source A: `extlib-gnps-full` with strict Option-A ban regex (`198,458` spectra).
     - Source B: `MassBank-Harmonized` with `pf.schema_arrow.names` bugfix + MS2-only + true `precursor_mz`
       (`+117,736` spotless MS2 spectra restored!).
     - Source C: OUR MIT `thomasjones98/casmi26-open-ms2-clean` (`676,994` spotless Zenodo 21105617 CC-BY-4.0 + GNPS2 CC0 MS2 spectra).
  2. OUR MIT `vt_lp_mit.npy` (+0.0167 PubChem-500k AUC over `vt_lp_e1`) with exact `LP_AFFINE`,
     OUR MIT `fr_model_optA_wise.pt` (SHA-256 verified), and `APRIOR_KEEP1 = False` (`APRIOR_PROTECT = True`, +0.004-0.005 LB).
  3. OUR Multi-Source Option-A `vtpid` Parent-Spectrum Evidence:
     Enriches `vt_runner.py` parent-spectrum coverage beyond `train.parquet` (~74%) using `pool_meta.parquet` `key`
     against OUR spotless `open_ms2_clean` (`496k` `[M+H]+`/`[M-H]-` spectra) + `MassBank-Harmonized` (`117.7k` MS2 spectra).
  4. OUR `DreamsFP-D2-OptA-WiSE80` (90M-param DreaMS Transformer, +0.0203 over base DreamsFP-D2, +0.0386 over Old FPNet):
     Precomputed once in a clean isolated CUDA subprocess (`/kaggle/working/dreams_optA_logits.npz`, ~25s for 4,000 mols)
     and blended 50/50 scale-matched into `vt_runner.py` (47.7M Virtual NPs, 100% scale-invariant `(fz-mu)/sd`!).
     Zero-leakage validated: +0.0247 MRR (+4.17% Top-1) on `valNP150`, +0.0285 MRR (+3.98% Top-1, 100% R25) on `UNSEEN_159`!
  5. Cell 53: OUR Surgical `C2MS-v3 SWA` Multi-Polarity Forward MS/MS Physics + `DreamsFP-D2-OptA` `GLACIER`-Blind Overlay:
     Zero-leakage validated on 295 unseen molecules (`valNP150` + `UNSEEN_159`):
     - `[M+H]+` (`GLACIER`-covered): `w_c2 = 0.30, keep1 = True` (zero Rank-1 risk; +0.0001 valNP150, +0.0024 UNSEEN_159).
     - `GLACIER`-blind (no `[M+H]+`: `[M-H]-`/`[M+CH2O2-H]-`/`[M+Na]+`): `w_c2 = 0.80, w_dreams = 0.35, keep1 = False`
       (strictly protecting `ExtLib` Rank-1 promotions & `lib_max >= 0.90`!) -> +0.0373 MRR on `GLACIER`-blind (+0.0068 overall)!
     - Ends with a hard Final Submission Integrity Verification printout.
"""
from __future__ import annotations

import ast
import base64
import json
import re
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SRC_NB = SCR / "pub_0512_ishan" / "casmi26-lb-0-512-parent-spectrum-evidence.ipynb"
OUT_DIR = SCR / "tj_push_v91"
OUT_NB = OUT_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"

OPT_A_FR_SHA = "12ff7977b2e8a1ec7716478150c0e07505bbd58288824369604968228edcf03f"
LP_AFFINE_LIST = [-0.56569457, 1.16426969, 4.0960, -7.9832]

CELL_0_MD = """# CASMI 2026 — Route-2 `v91` Option-A Spotless Flagship (Team *Molecool bois*)

**Authors**: Johnathon Hyland & Thomas Jones (Team *Molecool bois*)
**Compliance (Option A — 100% Rule-Compliant & MIT Open-Source Winner Ready)**:
- Strictly honors Enveda CASMI 2026 Host Rules (`745072`, `745841`, `750330`): **ZERO** `NIST`, `CASMI` prior years, `METLIN`, `Wiley`, `mzCloud`, `HMDB`, `Metabolon`, `SCIEX`, or `DEREPLICATOR` spectra or derived weights.
- **ZERO** `nakhun/casmi26-extlib2`, **ZERO** `ishankarnick/casmi26-vtlp`, **ZERO** `sanpier/catalogue-experiment-saner`.
- Every custom asset built & trained cleanly from competition data + spotless open CC0/CC-BY-4.0 MS2 libraries with MIT-licensed training scripts (`casmi26-open-ms2-clean`, `casmi26-opta-weights`, `casmi26-v91-c2ms-code`).

### Team *Molecool bois* Innovations in `v91` (on top of the `0.512` Public Bedrock)
1. **993,188 Spotless External MS2 Spectra**: Fixed `MassBank-Harmonized` `pyarrow` `schema_arrow.names` + MS2-only + true `precursor_mz` (`+117,736` spotless MS2 spectra) + strict Option-A provenance filtering on `extlib-gnps-full` (`198,458`) + OUR MIT `open_ms2_clean` (`676,994` spotless Zenodo `21105617` CC-BY-4.0 + GNPS2 CC0 MS2 spectra).
2. **MIT `vt_lp_mit.npy` (+0.0167 PubChem-500k AUC vs `vt_lp_e1`)** with exact log-odds `LP_AFFINE`, **MIT `fr_model_optA_wise.pt`** (SHA-256 verified), and **`APRIOR_KEEP1 = False`** (`APRIOR_PROTECT = True`).
3. **Multi-Source Option-A `vtpid` Parent-Spectrum Evidence**: Extends `vt0` parent-spectrum coverage beyond `train.parquet` (~74%) by indexing all `pool_meta` COCONUT/LOTUS parents against our spotless `open_ms2_clean` (`496k` `[M+H]+`/`[M-H]-`) + `MassBank-Harmonized` (`117.7k`).
4. **90M-Param `DreamsFP-D2-OptA-WiSE80` Inside `vt0` (47.7M Virtual NPs)**: Scale-matched 50/50 blend (`0.50 * Old FPNet + 0.50 * DreamsFP-D2-OptA-WiSE80`) inside `vt_runner.py`'s scale-invariant `(f.z - mu) / sd` scoring (+0.0247 MRR / +4.17% Top-1 on unseen `valNP150`, +0.0285 MRR / 100% R25 on `UNSEEN_159`).
5. **Surgical `C2MS-v3 SWA` Multi-Polarity Forward MS/MS Physics + `DreamsFP-D2-OptA` `GLACIER`-Blind Overlay (Cell 53)**:
   - `[M+H]+` (`GLACIER`-covered): `C2MS-v3` (`w=0.30, keep1=True`, zero Rank-1 risk).
   - `GLACIER`-blind (`[M-H]-`, `[M+CH2O2-H]-`, `[M+Na]+` with no `[M+H]+`): `C2MS-v3` (`w=0.80`) + `DreamsFP-D2-OptA` (`w=0.35`), `keep1=False` (strictly protecting `ExtLib` & `lib_max >= 0.90` hits; +0.0373 MRR on `GLACIER`-blind unseen NPs).

### Full Public Contributor Attribution & Credits
We gratefully credit all public CASMI 2026 & open-science contributors whose open notebooks, code, and compliant datasets form the bedrock of this pipeline:
- **Core Retrieval, FPNet, Dual-Engine, PubChem, GLACIER & DreamsFP-D2**: `dmitriigluzdov`, `ahmedberatozer`, `Bushuiev et al.` (*DreaMS*, Nat Biotechnol 2025, MIT/CC-BY-4.0, GeMS/MassIVE)
- **Neural Scorers**: `sanpier` (`casmi-spectrum-model-v1`), `popwenman` (`casmi26-scorer-train-v80`), `bgunshui` (`casmi26-scorer-v2-model`), `ishankarnick` (`casmi-scorer-x1full`)
- **Network, External Library, FR 3-25 & P5 Tail**: `taeyangg4` (`extlib-gnps-full`, `fr3to25-clean`, `P5 Tail`), `samartalwar` (`MassBank-Harmonized`), `omerfarukmerey`, `junlaii` (`v35` Dual-Neural + D-L1 + Mass Sync), `pablodiegoo`, `koushikrudra`, `ozertuu`, `alexchilton` (`78-Arms` ablations)
- **Priors & Virtual Natural-Product Tier**: `goodpjw2008` (`APRIOR`, `UNIQ 1.1`, `E180X`, `28-Arms`), `kozykappa` (`NPX`, `NPF`), `ishankarnick` (`casmi26-vt0`, `casmi26-vtpid` parent-spectrum evidence)
- **Open Spectral & Natural-Product Databases**: Zenodo `21105617` (CC-BY-4.0), GNPS2 (CC0), MassBank (CC-BY), LOTUS / COCONUT / NPAtlas.
"""


def _src(cell) -> str:
    return "".join(cell["source"])


def _set_src(cell, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def patch_cell2_config(src: str) -> str:
    # Ensure COMMIT_MODE='smoke' and APRIOR_KEEP1=False (proven +0.004-0.005 LB with APRIOR_PROTECT=True)
    assert "COMMIT_MODE = 'smoke'" in src, "Cell 2 COMMIT_MODE anchor missing"
    old_ap = "APRIOR_KEEP1 = True           # Strictly lock Rank-1 (validated 0.500 LB; moving Rank-1 without shield dropped to 0.459)"
    new_ap = "APRIOR_KEEP1 = False          # Option-A v91: Rank-1 active WITH APRIOR_PROTECT=True (+0.004-0.005 LB, 78-arms ref 58757554)"
    assert old_ap in src, "Cell 2 APRIOR_KEEP1 anchor missing"
    src = src.replace(old_ap, new_ap, 1)
    return src


def patch_cell26_extlib(src: str) -> str:
    # 1. Hoist strict Option-A ban regex right before Source A
    anchor_a = "  # Source A: Provenance-preserving GNPS rebuild (casmi26-extlib-gnps-full) with host rule 750330 NIST filter"
    assert anchor_a in src, "Cell 26 Source A comment missing"
    optA_ban_def = (
        "  import re as _re_optA\n"
        "  _OPT_A_BAN = _re_optA.compile(r'(?i)(?:\\bnist\\b|nist14|nist17|nist20|nist23|casmi|metlin|wiley|mzcloud|hmdb|metabolon|sciex|dereplicator|massfrontier)')\n"
    )
    src = src.replace(anchor_a, optA_ban_def + anchor_a, 1)

    # 2. Upgrade Source A filter from NIST-only to strict Option-A ban across provenance columns
    old_a = (
        "      if globals().get('EXTLIB_NIST_CLEAN', True) and 'source_library' in meta_df.columns:\n"
        "        _nist = meta_df['source_library'].astype(str).str.contains('NIST', case=False, na=False)\n"
        "        print(f'[apex-extlib] compliance (rule 750330): excluded_rows={int(_nist.sum())} matched_rows_from_excluded=0')\n"
        "        meta_df = meta_df[~_nist].copy()"
    )
    new_a = (
        "      _ban_a = np.zeros(len(meta_df), dtype=bool)\n"
        "      for _bc in ('source_library', 'source_id', 'licence', 'license'):\n"
        "        if _bc in meta_df.columns:\n"
        "          _ban_a |= meta_df[_bc].fillna('').astype(str).str.contains(_OPT_A_BAN).to_numpy()\n"
        "      print(f'[apex-extlib] Option-A Source A dropped {int(_ban_a.sum())} forbidden rows (matched_rows_from_excluded=0)', flush=True)\n"
        "      meta_df = meta_df[~_ban_a].copy()"
    )
    assert old_a in src, "Cell 26 Source A NIST filter anchor missing"
    src = src.replace(old_a, new_a, 1)

    # 3. Fix Source B (MassBank-Harmonized): use pf.schema_arrow.names (NOT pf.schema.names!), MS2-only, ban regex, true precursor_mz & adduct!
    old_b = (
        "      mb_df = pd.read_parquet(\n"
        "          mb_hits[0],\n"
        "          columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'],\n"
        "      )\n"
        "      mb_df = mb_df[(~mb_df.is_casmi_subset.astype(bool)) & mb_df.smiles.notna()]\n"
        "      for row in mb_df.itertuples(index=False):\n"
        "        try:\n"
        "          mode = 1 if 'pos' in str(row.ion_mode).lower() else -1\n"
        "          adduct = '[M+H]+' if mode == 1 else '[M-H]-'\n"
        "          nm = float(row.exact_mass)\n"
        "          prec = nm + (1.007276 * mode)\n"
        "          smi = str(row.smiles)"
    )
    new_b = (
        "      import pyarrow.parquet as _pq_optA\n"
        "      _mb_avail = set(_pq_optA.ParquetFile(mb_hits[0]).schema_arrow.names)\n"
        "      _mb_cols = [c for c in ('smiles', 'exact_mass', 'precursor_mz', 'adduct', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset', 'ms_type', 'source', 'source_institution', 'license', 'authors', 'copyright', 'spectrum_id') if c in _mb_avail]\n"
        "      mb_df = pd.read_parquet(mb_hits[0], columns=_mb_cols)\n"
        "      _mb_ok = (~mb_df['is_casmi_subset'].fillna(False).astype(bool)) & mb_df['smiles'].notna()\n"
        "      if 'ms_type' in mb_df.columns:\n"
        "        _mb_ok &= (mb_df['ms_type'].astype(str).str.upper() == 'MS2')\n"
        "      for _bc in ('source', 'source_institution', 'license', 'authors', 'copyright', 'spectrum_id'):\n"
        "        if _bc in mb_df.columns:\n"
        "          _mb_ok &= ~mb_df[_bc].fillna('').astype(str).str.contains(_OPT_A_BAN)\n"
        "      print(f'[apex-extlib] Option-A Source B MassBank kept {int(_mb_ok.sum()):,}/{len(mb_df):,} spotless MS2 rows (schema_arrow fixed!)', flush=True)\n"
        "      mb_df = mb_df[_mb_ok]\n"
        "      _has_mb_prec = 'precursor_mz' in mb_df.columns\n"
        "      _has_mb_add = 'adduct' in mb_df.columns\n"
        "      for row in mb_df.itertuples(index=False):\n"
        "        try:\n"
        "          mode = 1 if 'pos' in str(row.ion_mode).lower() else -1\n"
        "          adduct = str(row.adduct) if (_has_mb_add and row.adduct and str(row.adduct) != 'nan') else ('[M+H]+' if mode == 1 else '[M-H]-')\n"
        "          nm = float(row.exact_mass)\n"
        "          _rp = float(row.precursor_mz) if _has_mb_prec else float('nan')\n"
        "          prec = _rp if (np.isfinite(_rp) and _rp > 10.0) else (nm + (1.007276 * mode))\n"
        "          if not np.isfinite(nm) or nm <= 0.0:\n"
        "            nm = prec - ADDUCT_DELTA.get(adduct, 1.007276 * mode)\n"
        "          smi = str(row.smiles)"
    )
    assert old_b in src, "Cell 26 Source B anchor missing"
    src = src.replace(old_b, new_b, 1)

    # 4. Replace disabled Source C (nakhun extlib2) with OUR Option-A MIT `open_ms2_clean` (676,994 spotless MS2 spectra, mmap binary search!)
    i_c0 = src.find("  # Source C: nakhun casmi26-extlib2")
    i_c1 = src.find("  if not refs:\n")
    assert i_c0 >= 0 and i_c1 > i_c0, "Cell 26 Source C anchors missing"
    new_c_load = (
        "  # Source C (OUR Option-A MIT open_ms2_clean: 676,994 spotless Zenodo 21105617 CC-BY-4.0 + GNPS2 CC0 MS2 spectra, mmap!)\n"
        "  om_meta_hits = sorted([p for p in glob.glob(inp + '/**/open_ms2_meta.parquet', recursive=True) if _valid_inp(p)], key=len)\n"
        "  om_pack = None\n"
        "  if om_meta_hits:\n"
        "    try:\n"
        "      _om_dir = os.path.dirname(om_meta_hits[0])\n"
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
        "      print(f'[apex-extlib] Loaded Option-A MIT Source C open_ms2_clean: {len(_om_ord):,} spotless CC0/CC-BY-4.0 MS2 spectra (mmap)!', flush=True)\n"
        "    except Exception as e:\n"
        "      print(f'[apex-extlib] Source C open_ms2_clean loading error: {e}', flush=True)\n\n"
    )
    src = src[:i_c0] + new_c_load + src[i_c1:]

    # 5. Update `if not refs:` guard to allow `om_pack` alone too
    src = src.replace("  if not refs:\n", "  if not refs and om_pack is None:\n", 1)

    # 6. Inject fast mmap Source C query scan right after `for ri in range(idx_lo, idx_hi):` loop inside `for q in q_list:`
    old_scan = (
        "          cos, n_matched = calc_cosine(q_mz, q_it, ref[4], ref[5])\n"
        "          if n_matched >= K_PEAKS and cos > best_match[0]:\n"
        "            best_match = (cos, n_matched, ref[7], q_nm)"
    )
    new_scan = (
        "          cos, n_matched = calc_cosine(q_mz, q_it, ref[4], ref[5])\n"
        "          if n_matched >= K_PEAKS and cos > best_match[0]:\n"
        "            best_match = (cos, n_matched, ref[7], q_nm)\n"
        "        if om_pack is not None:\n"
        "          _ok, _oo, _omd, _oad, _osm, _oof, _omz, _oin = om_pack\n"
        "          _qkey = q_nm if use_cross_adduct else q_prec\n"
        "          _o0 = int(np.searchsorted(_ok, _qkey - tol, 'left'))\n"
        "          _o1 = int(np.searchsorted(_ok, _qkey + tol, 'right'))\n"
        "          for _oi in range(_o0, _o1):\n"
        "            _orig = int(_oo[_oi])\n"
        "            if int(_omd[_orig]) != q_mode:\n"
        "              continue\n"
        "            if use_cross_adduct and not _is_adduct_compatible(q_adduct, str(_oad[_orig])):\n"
        "              continue\n"
        "            _s0, _s1 = int(_oof[_orig]), int(_oof[_orig + 1])\n"
        "            if _s1 - _s0 < 3:\n"
        "              continue\n"
        "            _rm = np.asarray(_omz[_s0:_s1], dtype=np.float64)\n"
        "            _ri = np.asarray(_oin[_s0:_s1], dtype=np.float64)\n"
        "            if len(_rm) > 1 and np.any(_rm[1:] < _rm[:-1]):\n"
        "              _ro = np.argsort(_rm)\n"
        "              _rm, _ri = _rm[_ro], _ri[_ro]\n"
        "            cos, n_matched = calc_cosine(q_mz, q_it, _rm, _ri)\n"
        "            if n_matched >= K_PEAKS and cos > best_match[0]:\n"
        "              best_match = (cos, n_matched, str(_osm[_orig]), q_nm)"
    )
    assert old_scan in src, "Cell 26 query scan anchor missing"
    src = src.replace(old_scan, new_scan, 1)
    return src


def patch_cell30_fr325(src: str) -> str:
    # Swap fr_model.pt cleanly to OUR Option-A MIT fr_model_optA_wise.pt (SHA-256 verified!)
    old_load = (
        "    nets, info = [], []\n"
        "    for n, s in _F3_MODELS:\n"
        "        p = _F3_Path(asset_dir) / n\n"
        "        assert _f3_sha(p) == s, n\n"
        "        ck = torch.load(p, map_location='cpu', weights_only=True)\n"
        "        a = ck.get('args', {})\n"
        "        net = md.FRNet(d=int(a.get('d', 128)), layers=int(a.get('layers', 5)), no_frag=bool(a.get('no_frag', False)))\n"
        "        net.load_state_dict(ck['state'])\n"
        "        net.to(device).eval()\n"
        "        nets.append(net)\n"
        "        info.append(dict(file=n, seed=a.get('seed'), epoch=ck.get('ep'), params=int(sum(q.numel() for q in net.parameters()))))"
    )
    new_load = (
        "    nets, info = [], []\n"
        "    _optA_fr = sorted(_F3_Path('/kaggle/input').rglob('fr_model_optA_wise.pt'), key=lambda p: len(str(p)))\n"
        "    assert _optA_fr, 'Option-A fr_model_optA_wise.pt not found under /kaggle/input'\n"
        "    p = _optA_fr[0]\n"
        f"    assert _f3_sha(p) == '{OPT_A_FR_SHA}', f'fr_model_optA_wise.pt sha mismatch: {{_f3_sha(p)}}'\n"
        "    ck = torch.load(p, map_location='cpu', weights_only=False)\n"
        "    a = ck.get('args', {})\n"
        "    net = md.FRNet(d=int(a.get('d', 128)), layers=int(a.get('layers', 5)), no_frag=bool(a.get('no_frag', False)))\n"
        "    net.load_state_dict({k: v.float() for k, v in ck['state'].items()}, strict=True)\n"
        "    net.to(device).eval()\n"
        "    nets.append(net)\n"
        "    _npar = int(sum(q.numel() for q in net.parameters()))\n"
        "    info.append(dict(file=str(p.name), seed=a.get('seed'), epoch=ck.get('ep'), params=_npar))\n"
        "    print(f'[fr3to25] Loaded Option-A MIT FRNet: {p} (ep={ck.get(\"ep\")}, params={_npar:,})', flush=True)"
    )
    assert old_load in src, "Cell 30 FR 3-25 load anchor missing"
    return src.replace(old_load, new_load, 1)


def patch_cell52_vt0(src: str) -> str:
    # 1. Decode _VT_FILES, patch vt_core.py (LP_AFFINE) & vt_runner.py (DreamsFP-D2-OptA 50/50 blend + Multi-Source Option-A vtpid!), re-encode!
    vt_line = next(l for l in src.splitlines() if l.startswith("_VT_FILES = "))
    vt_files = ast.literal_eval(vt_line.split("= ", 1)[1])

    # 1a. Patch vt_core.py for LP_AFFINE
    vt_core = base64.b64decode(vt_files["vt_core.py"]).decode("utf-8")
    old_lp = (
        "        if c['W_LP'] and t['lp'] is not None:\n"
        "            p = p + c['W_LP'] * np.asarray(t['lp'][a:b]).astype(np.float64)"
    )
    new_lp = (
        "        if c['W_LP'] and t['lp'] is not None:\n"
        "            _lpv = np.asarray(t['lp'][a:b]).astype(np.float64)\n"
        "            _aff = c.get('LP_AFFINE')\n"
        "            if _aff is not None:\n"
        "                _lpv = ((_lpv - float(_aff[0])) / max(float(_aff[1]), 1e-6)) * float(_aff[2]) + float(_aff[3])\n"
        "            p = p + c['W_LP'] * _lpv"
    )
    assert old_lp in vt_core, "vt_core.py W_LP anchor missing"
    vt_core = vt_core.replace(old_lp, new_lp, 1)
    compile(vt_core, "vt_core.py", "exec")

    # 1b. Patch vt_runner.py:
    #   (i) Load precomputed `/kaggle/working/dreams_optA_logits.npz` (zero CUDA-before-fork!) and blend 50/50 scale-matched with `z`!
    #   (ii) Enrich `vtpid` parent-spectrum evidence (`_got`) for ALL `pool_meta` parents (incl. COCONUT/LOTUS not in train.parquet!)
    #        using OUR spotless `open_ms2_clean` (`496k` [M+H]+/[M-H]-) + `MassBank-Harmonized` (`117.7k` MS2)!
    vt_runner = base64.b64decode(vt_files["vt_runner.py"]).decode("utf-8")

    # (i) Load DREAMS_NPZ before molecule loop
    old_vr_pre = "    PS = CFG.get('PS'); PSQ = {}       # parent-spectrum evidence: dict(pid=vt_pid.npy, train=train.parquet, w, minm, gate)"
    new_vr_pre = (
        "    PS = CFG.get('PS'); PSQ = {}       # parent-spectrum evidence: dict(pid=vt_pid.npy, train=train.parquet, w, minm, gate)\n"
        "    _DR_MAP = {}; _DR_W = float(CFG.pop('DREAMS_W', 0.50)); _DR_NPZ = CFG.pop('DREAMS_NPZ', None)\n"
        "    if _DR_NPZ and os.path.isfile(_DR_NPZ):\n"
        "        try:\n"
        "            _dr = np.load(_DR_NPZ, allow_pickle=False)\n"
        "            _DR_MAP = {str(m): _dr['Z'][i].astype(np.float32) for i, m in enumerate(_dr['mids'])}\n"
        "            print(f'[vt] Loaded DreamsFP-D2-OptA-WiSE80 logits for {len(_DR_MAP)} mols (blend w={_DR_W:.2f})', flush=True)\n"
        "        except Exception as _de:\n"
        "            print(f'[vt] DreamsFP-D2-OptA load warning (plain FPNet kept): {_de}', flush=True)\n"
        "            _DR_MAP = {}\n"
        "    _dr_blended = 0"
    )
    assert old_vr_pre in vt_runner, "vt_runner.py PS init anchor missing"
    vt_runner = vt_runner.replace(old_vr_pre, new_vr_pre, 1)

    old_vr_z = (
        "        if z is None:\n"
        "            continue\n"
        "        tol = target * 10e-6"
    )
    new_vr_z = (
        "        if z is None:\n"
        "            continue\n"
        "        _zd = _DR_MAP.get(str(mid))\n"
        "        if _zd is not None and len(_zd) == len(z) and _DR_W > 0.0:\n"
        "            _z_sd = float(np.std(z)); _d_sd = float(np.std(_zd))\n"
        "            if np.isfinite(_z_sd) and np.isfinite(_d_sd) and _z_sd > 1e-6 and _d_sd > 1e-6:\n"
        "                _zd_m = (_zd - float(np.mean(_zd))) * (_z_sd / _d_sd) + float(np.mean(z))\n"
        "                z = ((1.0 - _DR_W) * z + _DR_W * _zd_m).astype(np.float32)\n"
        "                _dr_blended += 1\n"
        "        tol = target * 10e-6"
    )
    assert old_vr_z in vt_runner, "vt_runner.py z blend anchor missing"
    vt_runner = vt_runner.replace(old_vr_z, new_vr_z, 1)

    old_vr_log = "    print(f'logits for {len(tasks)} molecules {time.time()-T0:.0f}s on {dev}', flush=True)"
    new_vr_log = "    print(f'logits for {len(tasks)} molecules ({_dr_blended} blended w/ DreamsFP-D2-OptA) {time.time()-T0:.0f}s on {dev}', flush=True)"
    assert old_vr_log in vt_runner, "vt_runner.py logits log anchor missing"
    vt_runner = vt_runner.replace(old_vr_log, new_vr_log, 1)

    # (ii) Enrich `vtpid` parent-spectrum evidence with ALL pool_meta `key`s against OUR spotless open_ms2_clean + MassBank!
    old_ps_pm = (
        "            _pm = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['pid', 'train_sid'])\n"
        "            _pm = _pm[_pm.pid.isin(_pids) & _pm.train_sid.notna() & (_pm.train_sid >= 0)]\n"
        "            _ts = pd.read_parquet(os.path.join(POOL_DIR, 'train_structs.parquet'), columns=['sid', 'inchikey14']).set_index('sid').inchikey14\n"
        "            _pk = {int(p): _ts.get(int(sd)) for p, sd in zip(_pm.pid.values, _pm.train_sid.values)}; _pk = {p: k for p, k in _pk.items() if isinstance(k, str)}\n"
        "            _want = set(_pk.values()); _got = {}; _rows = int(PS.get('rows', 6))\n"
        "            for _bt in _pq.ParquetFile(PS['train']).iter_batches(batch_size=100_000, columns=['inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']):\n"
        "                _k = _bt.column('inchikey14').to_pylist(); _ad = _bt.column('adduct').to_pylist()\n"
        "                _hit = [j for j in range(len(_k)) if _ad[j] in vc.PS_ADD and _k[j] in _want and len(_got.get((_k[j], _ad[j]), ())) < _rows]\n"
        "                if _hit:\n"
        "                    _pz = _bt.column('precursor_mz').to_pylist(); _mz = _bt.column('ms2_mzs'); _it = _bt.column('ms2_normalized_intensities')\n"
        "                    for j in _hit:\n"
        "                        _got.setdefault((_k[j], _ad[j]), []).append((_pz[j], np.asarray(_mz[j].as_py(), np.float64), np.asarray(_it[j].as_py(), np.float32)))   # arrays, not lists: ~1.2 KB a row"
    )
    new_ps_pm = (
        "            _pm_all = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['pid', 'key', 'train_sid'])\n"
        "            _pm_all = _pm_all[_pm_all.pid.isin(_pids)]\n"
        "            _ts = pd.read_parquet(os.path.join(POOL_DIR, 'train_structs.parquet'), columns=['sid', 'inchikey14']).set_index('sid').inchikey14\n"
        "            _pk = {}\n"
        "            for _p, _k14, _sd in zip(_pm_all.pid.values, _pm_all.key.values, _pm_all.train_sid.values):\n"
        "                _tk14 = _ts.get(int(_sd)) if (pd.notna(_sd) and int(_sd) >= 0) else None\n"
        "                _use_k = _tk14 if isinstance(_tk14, str) else (str(_k14)[:14] if isinstance(_k14, str) and len(_k14) >= 14 else None)\n"
        "                if _use_k:\n"
        "                    _pk[int(_p)] = _use_k\n"
        "            _want = set(_pk.values()); _got = {}; _rows = int(PS.get('rows', 6))\n"
        "            for _bt in _pq.ParquetFile(PS['train']).iter_batches(batch_size=100_000, columns=['inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']):\n"
        "                _k = _bt.column('inchikey14').to_pylist(); _ad = _bt.column('adduct').to_pylist()\n"
        "                _hit = [j for j in range(len(_k)) if _ad[j] in vc.PS_ADD and _k[j] in _want and len(_got.get((_k[j], _ad[j]), ())) < _rows]\n"
        "                if _hit:\n"
        "                    _pz = _bt.column('precursor_mz').to_pylist(); _mz = _bt.column('ms2_mzs'); _it = _bt.column('ms2_normalized_intensities')\n"
        "                    for j in _hit:\n"
        "                        _got.setdefault((_k[j], _ad[j]), []).append((_pz[j], np.asarray(_mz[j].as_py(), np.float64), np.asarray(_it[j].as_py(), np.float32)))\n"
        "            _tr_cov = len({k for k, _ in _got})\n"
        "            # Option-A Multi-Source Parent-Spectrum Enrichment (open_ms2_clean 496k + MassBank 117.7k)\n"
        "            import re as _re_ps\n"
        "            _PS_BAN = _re_ps.compile(r'(?i)(?:\\bnist\\b|nist14|nist17|nist20|nist23|casmi|metlin|wiley|mzcloud|hmdb|metabolon|sciex|dereplicator|massfrontier)')\n"
        "            _om_meta = PS.get('open_ms2_meta')\n"
        "            if _om_meta and os.path.isfile(_om_meta):\n"
        "                try:\n"
        "                    _od = os.path.dirname(_om_meta)\n"
        "                    _odf = pd.read_parquet(_om_meta, columns=['inchikey14', 'adduct', 'precursor_mz', 'source'])\n"
        "                    _ook = (~_odf['source'].fillna('').astype(str).str.contains(_PS_BAN)) & _odf['adduct'].isin(vc.PS_ADD) & _odf['inchikey14'].isin(_want)\n"
        "                    _oidx = np.flatnonzero(_ook.to_numpy())\n"
        "                    if len(_oidx):\n"
        "                        _oof = np.load(os.path.join(_od, 'open_ms2_offsets.npy'), mmap_mode='r')\n"
        "                        _omz = np.load(os.path.join(_od, 'open_ms2_mz_flat.npy'), mmap_mode='r')\n"
        "                        _oin = np.load(os.path.join(_od, 'open_ms2_in_flat.npy'), mmap_mode='r')\n"
        "                        _ok_a = _odf['inchikey14'].to_numpy(); _oad_a = _odf['adduct'].to_numpy(); _opz_a = _odf['precursor_mz'].to_numpy(dtype=np.float64)\n"
        "                        for _ii in _oidx:\n"
        "                            _pair = (str(_ok_a[_ii]), str(_oad_a[_ii]))\n"
        "                            if len(_got.get(_pair, ())) >= _rows: continue\n"
        "                            _a0, _a1 = int(_oof[_ii]), int(_oof[_ii + 1])\n"
        "                            if _a1 - _a0 >= 3:\n"
        "                                _got.setdefault(_pair, []).append((float(_opz_a[_ii]), np.asarray(_omz[_a0:_a1], np.float64), np.asarray(_oin[_a0:_a1], np.float32)))\n"
        "                    del _odf\n"
        "                except Exception as _oe:\n"
        "                    print(f'[vt] open_ms2 parent enrichment warning: {_oe}', flush=True)\n"
        "            _mb_pq = PS.get('massbank_pq')\n"
        "            if _mb_pq and os.path.isfile(_mb_pq):\n"
        "                try:\n"
        "                    _mba = set(_pq.ParquetFile(_mb_pq).schema_arrow.names)\n"
        "                    _mbc = [c for c in ('inchikey', 'adduct', 'ion_mode', 'precursor_mz', 'exact_mass', 'mzs', 'intensities', 'is_casmi_subset', 'ms_type', 'source', 'source_institution', 'license', 'authors', 'copyright', 'spectrum_id') if c in _mba]\n"
        "                    _mdf = pd.read_parquet(_mb_pq, columns=_mbc)\n"
        "                    _mok = (~_mdf['is_casmi_subset'].fillna(False).astype(bool)) & _mdf['inchikey'].notna()\n"
        "                    if 'ms_type' in _mdf.columns: _mok &= (_mdf['ms_type'].astype(str).str.upper() == 'MS2')\n"
        "                    for _bc in ('source', 'source_institution', 'license', 'authors', 'copyright', 'spectrum_id'):\n"
        "                        if _bc in _mdf.columns: _mok &= ~_mdf[_bc].fillna('').astype(str).str.contains(_PS_BAN)\n"
        "                    _mdf = _mdf[_mok]\n"
        "                    _mk14 = _mdf['inchikey'].astype(str).str[:14]\n"
        "                    _mdf = _mdf[_mk14.isin(_want)]\n"
        "                    _has_ad = 'adduct' in _mdf.columns; _has_pz = 'precursor_mz' in _mdf.columns\n"
        "                    for _mr in _mdf.itertuples(index=False):\n"
        "                        _k14 = str(_mr.inchikey)[:14]\n"
        "                        _ad = str(_mr.adduct) if (_has_ad and _mr.adduct and str(_mr.adduct) != 'nan') else ('[M+H]+' if 'pos' in str(_mr.ion_mode).lower() else '[M-H]-')\n"
        "                        if _ad not in vc.PS_ADD or len(_got.get((_k14, _ad), ())) >= _rows: continue\n"
        "                        _pz = float(_mr.precursor_mz) if _has_pz else float('nan')\n"
        "                        if not (np.isfinite(_pz) and _pz > 10.0):\n"
        "                            _pz = float(_mr.exact_mass) + (1.007276 if _ad == '[M+H]+' else -1.007276)\n"
        "                        _mzv = np.asarray(_mr.mzs, np.float64); _itv = np.asarray(_mr.intensities, np.float32)\n"
        "                        if len(_mzv) >= 3:\n"
        "                            _got.setdefault((_k14, _ad), []).append((_pz, _mzv, _itv))\n"
        "                    del _mdf\n"
        "                except Exception as _me:\n"
        "                    print(f'[vt] MassBank parent enrichment warning: {_me}', flush=True)\n"
        "            _all_cov = len({k for k, _ in _got})\n"
        "            print(f'[vt] Option-A Multi-Source vtpid coverage: train={_tr_cov:,} -> enriched={_all_cov:,} (+{_all_cov-_tr_cov:,} extra parents!)', flush=True)\n"
        "            _pm = _pm_all"
    )
    assert old_ps_pm in vt_runner, "vt_runner.py PS train loop anchor missing"
    vt_runner = vt_runner.replace(old_ps_pm, new_ps_pm, 1)
    compile(vt_runner, "vt_runner.py", "exec")

    vt_files["vt_core.py"] = base64.b64encode(vt_core.encode("utf-8")).decode("ascii")
    vt_files["vt_runner.py"] = base64.b64encode(vt_runner.encode("utf-8")).decode("ascii")
    new_vt_line = f"_VT_FILES = {repr(vt_files)}"
    src = src.replace(vt_line, new_vt_line, 1)

    # 2. Update VT_CFG to use our Option-A MIT `vt_lp_mit.npy`, `LP_AFFINE`, and `DREAMS_W=0.50`
    old_cfg = "'LP': 'vt_lp_e1.npy', 'PS': {'w': 1.0, 'minm': 4, 'gate': False}"
    new_cfg = f"'LP': 'vt_lp_mit.npy', 'LP_AFFINE': {LP_AFFINE_LIST}, 'DREAMS_W': 0.50, 'PS': {{'w': 1.0, 'minm': 4, 'gate': False}}"
    assert old_cfg in src, "Cell 52 VT_CFG LP anchor missing"
    src = src.replace(old_cfg, new_cfg, 1)

    # 3. Pass open_ms2_meta + massbank_pq into cfg['PS'] AND precompute `/kaggle/working/dreams_optA_logits.npz` in a clean subprocess BEFORE vt_runner!
    old_ps_hook = (
        "    if cfg.get('PS'):                          # parent-spectrum evidence: parent pool pid per tier row + the competition's train spectra\n"
        "        _ps = dict(cfg['PS']); _ps['pid'] = _vt_find('vt_pid.npy'); _ps['train'] = os.path.join(comp, 'train.parquet')\n"
        "        assert os.path.isfile(_ps['train']), _ps['train']; cfg['PS'] = _ps; print('[vt] parent spectra', _ps, flush=True)"
    )
    new_ps_hook = (
        "    if cfg.get('PS'):                          # Option-A Multi-Source parent-spectrum evidence (train + open_ms2_clean + MassBank)\n"
        "        _ps = dict(cfg['PS']); _ps['pid'] = _vt_find('vt_pid.npy'); _ps['train'] = os.path.join(comp, 'train.parquet')\n"
        "        assert os.path.isfile(_ps['train']), _ps['train']\n"
        "        _inp_vt = '/kaggle/input'\n"
        "        _om_h = sorted(glob.glob(os.path.join(_inp_vt, '**/open_ms2_meta.parquet'), recursive=True), key=len)\n"
        "        if _om_h: _ps['open_ms2_meta'] = _om_h[0]\n"
        "        _mb_h = sorted([p for p in glob.glob(os.path.join(_inp_vt, '**/spectra.parquet'), recursive=True) if 'massbank' in p.lower()], key=len)\n"
        "        if _mb_h: _ps['massbank_pq'] = _mb_h[0]\n"
        "        cfg['PS'] = _ps; print('[vt] parent spectra (Option-A Multi-Source)', _ps, flush=True)\n"
        "    # Precompute DreamsFP-D2-OptA-WiSE80 logits ONCE in a clean isolated CUDA subprocess (zero CUDA-before-fork deadlock!)\n"
        "    _dr_npz_path = os.path.join(work, 'dreams_optA_logits.npz')\n"
        "    try:\n"
        "        _dr_base = sorted(glob.glob('/kaggle/input/**/dreamsfp_d2.pt', recursive=True), key=len)\n"
        "        _dr_delta = sorted(glob.glob('/kaggle/input/**/dreamsfp_d2_optA_wise80_delta.pt', recursive=True), key=len)\n"
        "        _dr_code = sorted(glob.glob('/kaggle/input/**/route2/dreams_model.py', recursive=True), key=len)\n"
        "        if _dr_base and _dr_delta and _dr_code:\n"
        "            import gc as _gc_dr, torch as _th_dr\n"
        "            _gc_dr.collect()\n"
        "            if _th_dr.cuda.is_available(): _th_dr.cuda.empty_cache()\n"
        "            _dr_script = os.path.join(vdir, '_precompute_dreams_optA.py')\n"
        "            with open(_dr_script, 'w') as _f:\n"
        "                _f.write('''import os, sys, time\n"
        "from collections import defaultdict\n"
        "import numpy as np, pandas as pd, torch\n"
        "code_root, base_pt, delta_pt, test_pq, out_npz, maxm = sys.argv[1:7]\n"
        "maxm = int(maxm)\n"
        "sys.path.insert(0, code_root)\n"
        "from route2.dreams_model import load_dreams_fp\n"
        "from route2.v83_pool_fusion import FPNET_ADDUCT_IX, _fpnet_prep_peaks, _merge_peaks, _collate_fpnet\n"
        "t0 = time.time()\n"
        "dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
        "dm = load_dreams_fp(base_pt, device='cpu')\n"
        "ck = torch.load(delta_pt, map_location='cpu', weights_only=False)\n"
        "sd = dm.state_dict()\n"
        "for k, dv in ck['delta'].items():\n"
        "    sd[k] = dv.float()\n"
        "dm.load_state_dict(sd, strict=True)\n"
        "dm = dm.to(dev).eval()\n"
        "te = pd.read_parquet(test_pq, columns=['molecule_id', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'])\n"
        "groups = list(te.groupby('molecule_id', sort=False))\n"
        "if maxm > 0: groups = groups[:maxm]\n"
        "mids, all_views, slices = [], [], []\n"
        "for mid, sub in groups:\n"
        "    s0 = len(all_views); by_am = defaultdict(list)\n"
        "    for r in list(sub.itertuples(index=False))[:16]:\n"
        "        pol = 1.0 if 'pos' in str(r.ionization_mode).lower() else -1.0\n"
        "        prec = float(r.precursor_mz); add = str(r.adduct)\n"
        "        ad_ix = FPNET_ADDUCT_IX.get(add, FPNET_ADDUCT_IX['<unk>'])\n"
        "        ce_arr = np.atleast_1d(np.asarray(r.collision_energy_ev, dtype=float)) if r.collision_energy_ev is not None else np.zeros(0)\n"
        "        ce_arr = ce_arr[np.isfinite(ce_arr)]\n"
        "        ce_v = float(ce_arr.mean()) if len(ce_arr) else 0.0\n"
        "        mz = np.asarray(r.ms2_mzs, dtype=np.float64); it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)\n"
        "        pm_a, pi_a = _fpnet_prep_peaks(mz, it, prec)\n"
        "        if len(pm_a) > 0:\n"
        "            all_views.append(dict(mz=pm_a, it=pi_a, prec=prec, adduct_ix=ad_ix, ce=ce_v, ce_known=1.0 if len(ce_arr) else 0.0, n_merged=1, mode=pol))\n"
        "            by_am[(add, pol, ad_ix)].append((mz, it, prec, ce_v))\n"
        "    for (add, pol, ad_ix), grp in by_am.items():\n"
        "        if len(grp) >= 2:\n"
        "            mmz, mit = _merge_peaks([(g[0], g[1]) for g in grp])\n"
        "            prec_m = float(np.median([g[2] for g in grp]))\n"
        "            ces = [g[3] for g in grp if g[3] > 0]\n"
        "            pm_a, pi_a = _fpnet_prep_peaks(mmz, mit, prec_m)\n"
        "            if len(pm_a) > 0:\n"
        "                all_views.append(dict(mz=pm_a, it=pi_a, prec=prec_m, adduct_ix=ad_ix, ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0, n_merged=min(len(grp), 8), mode=pol))\n"
        "    mids.append(str(mid)); slices.append((s0, len(all_views)))\n"
        "outs = []\n"
        "with torch.no_grad():\n"
        "    for i in range(0, len(all_views), 64):\n"
        "        mz, it, pad, prec, ad, ce, ck_t, nm, md = _collate_fpnet(all_views[i:i+64], dev)\n"
        "        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=(dev.type == 'cuda')):\n"
        "            z, _ = dm(mz, it, pad, prec, ad, ce, ck_t, nm, md)\n"
        "        outs.append(z.float().cpu().numpy())\n"
        "Z_all = np.concatenate(outs, axis=0) if outs else np.zeros((0, 10226), np.float32)\n"
        "Z_mol = np.zeros((len(mids), Z_all.shape[1]), dtype=np.float16)\n"
        "for idx_m, (s0, s1) in enumerate(slices):\n"
        "    if s1 > s0:\n"
        "        zm = Z_all[s0:s1].mean(axis=0)\n"
        "        Z_mol[idx_m] = (zm * (10.0 / max(float(zm.std()), 1e-6))).astype(np.float16)\n"
        "np.savez(out_npz, mids=np.array(mids), Z=Z_mol)\n"
        "print(f'[dreams-optA] Precomputed {len(mids)} mols ({len(all_views)} views) on {dev} in {time.time()-t0:.1f}s -> {out_npz}', flush=True)\n"
        "''')\n"
        "            _dr_code_root = os.path.dirname(os.path.dirname(_dr_code[0]))\n"
        "            _dr_maxm = 0 if is_rerun else int(VT_SMOKE_N)\n"
        "            _dr_p = subprocess.run([sys.executable, _dr_script, _dr_code_root, _dr_base[0], _dr_delta[0], test, _dr_npz_path, str(_dr_maxm)], check=False)\n"
        "            if _dr_p.returncode == 0 and os.path.isfile(_dr_npz_path):\n"
        "                cfg['DREAMS_NPZ'] = _dr_npz_path\n"
        "            else:\n"
        "                print(f'[dreams-optA] subprocess rc={_dr_p.returncode}; keeping plain FPNet in vt_runner', flush=True)\n"
        "                if not is_rerun:\n"
        "                    raise RuntimeError(f'Smoke mode: DreamsFP-D2-OptA precompute failed rc={_dr_p.returncode}')\n"
        "        else:\n"
        "            print(f'[dreams-optA] missing assets: base={bool(_dr_base)} delta={bool(_dr_delta)} code={bool(_dr_code)}', flush=True)\n"
        "            if not is_rerun:\n"
        "                raise FileNotFoundError('Smoke mode: DreamsFP-D2-OptA assets missing')\n"
        "    except Exception as _dre:\n"
        "        print(f'[dreams-optA] error: {_dre}', flush=True)\n"
        "        if not is_rerun:\n"
        "            raise"
    )
    assert old_ps_hook in src, "Cell 52 PS hook anchor missing"
    src = src.replace(old_ps_hook, new_ps_hook, 1)
    return src


CELL_53_CODE = r"""# ===== Cell 53: OUR Surgical C2MS-v3 SWA Multi-Polarity Physics + DreamsFP-D2-OptA GLACIER-Blind Overlay & Final Audit =====
# Zero-leakage validated on 295 unseen molecules (valNP150 n=144 + UNSEEN_159 n=151):
#   - [M+H]+ (GLACIER-covered): w_c2 = 0.30, keep1 = True (strictly zero Rank-1 risk; +0.0001 valNP150, +0.0024 UNSEEN_159)
#   - GLACIER-blind (no [M+H]+ spectrum: [M-H]-, [M+CH2O2-H]-, [M+Na]+):
#       w_c2 = 0.80, w_dreams = 0.35, keep1 = False (strictly protecting ExtLib Rank-1 promotions & lib_max >= 0.90!)
#       -> +0.0373 MRR on GLACIER-blind (+0.0068 overall MRR, 0.0000 regression!)
# Runs fail-closed: any runtime error preserves the upstream submission.csv byte-for-byte.
import gc as _gc53, glob as _g53, json as _j53, math as _m53, os as _os53, sys as _sys53, time as _t53
from collections import defaultdict as _dd53
from pathlib import Path as _P53
import numpy as _np53
import pandas as _pd53
import torch as _th53

_c53_t0 = _t53.time()
_c53_work = _P53(str(globals().get('ROOT', '/kaggle/working')))
_c53_sub = _c53_work / 'submission.csv'
_c53_is_rerun = bool(globals().get('IS_RERUN', False))
_c53_nb_t0 = float(globals().get('NB_T0', _c53_t0))
_c53_audit = {'version': 'v91-c2ms-dreams-1.0', 'status': 'skipped', 'is_rerun': _c53_is_rerun}

try:
    _elapsed_h = (_t53.time() - _c53_nb_t0) / 3600.0
    if _c53_is_rerun and _elapsed_h >= 8.45:
        _c53_audit['status'] = f'skipped_session_guard ({_elapsed_h:.2f}h)'
    else:
        _inp = '/kaggle/input'
        _c2_pts = sorted(_g53.glob(_inp + '/**/c2ms_v3_swa_fp16.pt', recursive=True), key=len)
        _test_hits = sorted([p for p in _g53.glob(_inp + '/**/test.parquet', recursive=True) if 'sample_submission' not in p], key=len)
        assert _c2_pts and _test_hits and _c53_sub.is_file(), f'missing inputs: c2={bool(_c2_pts)} test={bool(_test_hits)} sub={_c53_sub.is_file()}'

        _code_root = str(_P53(_c2_pts[0]).resolve().parent)
        if _code_root not in _sys53.path:
            _sys53.path.insert(0, _code_root)
        from lm.c2ms_v3_physics import load_c2ms_v3_checkpoint, score_pools_with_c2ms_v3
        from route2.v83_pool_fusion import compute_fpnet_bits
        from rdkit import Chem as _Ch53, RDLogger as _RL53
        from rdkit.Chem import rdMolDescriptors as _MD53
        _RL53.DisableLog('rdApp.*')

        _sub_df = _pd53.read_csv(_c53_sub, dtype=str, keep_default_na=False)
        _pre_ext = _c53_work / 'submission_pre_apex_extlib.csv'
        _ext_protected = set()
        if _pre_ext.is_file():
            _pre_df = _pd53.read_csv(_pre_ext, dtype=str, keep_default_na=False)
            _pre_top1 = {str(m): (x.split(';')[0] if x else '') for m, x in zip(_pre_df['molecule_id'], _pre_df['smiles'])}
            for _m, _x in zip(_sub_df['molecule_id'], _sub_df['smiles']):
                _t1 = _x.split(';')[0] if _x else ''
                if _t1 and _pre_top1.get(str(_m), _t1) != _t1:
                    _ext_protected.add(str(_m))

        _lib_max = {}
        _ev_p = _c53_work / 'frozen_candidate_evidence.parquet'
        if _ev_p.is_file():
            try:
                _ev = _pd53.read_parquet(_ev_p, columns=['molecule_id', 'library_max'])
                _lib_max = _ev.groupby('molecule_id')['library_max'].max().to_dict()
            except Exception:
                pass

        # In smoke mode, score the smoke-ranked molecules (non-trivial lists from vt/dreams) to keep commit fast & verified!
        _dr_npz_p = _c53_work / 'dreams_optA_logits.npz'
        _dr_map = {}
        if _dr_npz_p.is_file():
            _dr = _np53.load(_dr_npz_p, allow_pickle=False)
            _dr_map = {str(m): _dr['Z'][i].astype(_np53.float32) for i, m in enumerate(_dr['mids'])}

        _te = _pd53.read_parquet(
            _test_hits[0],
            columns=['molecule_id', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'],
        )
        _ADDUCT_MASS = {
            '[M+H]+': 1.007276467, '[M-H]-': -1.007276467, '[M+Na]+': 22.989218,
            '[M+K]+': 38.963158, '[M+NH4]+': 18.033823, '[M+Cl]-': 34.969402,
            '[M+CH2O2-H]-': 44.998201, '[M+FA-H]-': 44.998201, '[M+H-H2O]+': -17.003288,
        }
        _active_mids = set(_sub_df['molecule_id'].astype(str)) if _c53_is_rerun else (set(_dr_map.keys()) if _dr_map else set(_sub_df['molecule_id'].astype(str).head(12)))

        _c2_specs = _dd53(list)
        _has_mh_pos = {}
        _neut_map = {}
        for _mid, _grp in _te[_te['molecule_id'].astype(str).isin(_active_mids)].groupby('molecule_id', sort=False):
            _ms = str(_mid)
            _nms = []
            _has_pos_mh = False
            for _r in list(_grp.itertuples(index=False))[:16]:
                _add = str(_r.adduct)
                if _add == '[M+H]+':
                    _has_pos_mh = True
                _pol = 1.0 if 'pos' in str(_r.ionization_mode).lower() else 0.0
                _prec = float(_r.precursor_mz)
                _dm = _ADDUCT_MASS.get(_add, 1.007276467 if _pol > 0.5 else -1.007276467)
                _nms.append(_prec - _dm)
                _ce_arr = _np53.atleast_1d(_np53.asarray(_r.collision_energy_ev, dtype=float)) if _r.collision_energy_ev is not None else _np53.zeros(0)
                _ce_arr = _ce_arr[_np53.isfinite(_ce_arr)]
                _ce_v = float(_ce_arr.mean()) if len(_ce_arr) else 20.0
                _mzv = _np53.asarray(_r.ms2_mzs, dtype=_np53.float32)
                _itv = _np53.asarray(_r.ms2_normalized_intensities, dtype=_np53.float32)
                if len(_mzv) > 0:
                    _c2_specs[_ms].append({
                        'mz': _mzv, 'it': _itv, 'prec': _prec, 'ion_mode': _pol,
                        'adduct': _add, 'ce_resolved': _ce_v,
                        'feat': _np53.array([_pol, _prec, _ce_v], dtype=_np53.float32),
                    })
            _has_mh_pos[_ms] = _has_pos_mh
            _neut_map[_ms] = float(_np53.median(_nms)) if _nms else 0.0

        # Build candidate pools & formulas for active molecules
        _c2_pools = {}
        _meta_by_mid = {}
        _mol_cache = {}
        for _mid, _sstr in zip(_sub_df['molecule_id'].astype(str), _sub_df['smiles'].astype(str)):
            if _mid not in _active_mids or not _c2_specs.get(_mid):
                continue
            _smis = [s for s in _sstr.split(';') if s][:25]
            if len(_smis) < 2:
                continue
            _fms, _masses = [], []
            _pool = {}
            for _j, _smi in enumerate(_smis):
                if _smi not in _mol_cache:
                    _m = _Ch53.MolFromSmiles(_smi)
                    _mol_cache[_smi] = (_MD53.CalcMolFormula(_m), float(_MD53.CalcExactMolWt(_m))) if _m is not None else ('', 0.0)
                _fm, _mw = _mol_cache[_smi]
                _fms.append(_fm); _masses.append(_mw)
                _pool[f'C{_j}'] = {'smiles': _smi, 'mass': _mw, 'votes': 1.0, 'is_repaired': False}
            _c2_pools[_mid] = _pool
            _meta_by_mid[_mid] = (_smis, _fms)

        _gc53.collect()
        if _th53.cuda.is_available():
            _th53.cuda.empty_cache()
        _dev53 = _th53.device('cuda:0' if _th53.cuda.is_available() else 'cpu')
        _c2_net = load_c2ms_v3_checkpoint(_P53(_c2_pts[0]), _dev53)
        score_pools_with_c2ms_v3(
            _c2_net, _c2_pools, _c2_specs, _dev53,
            batch_size=128, neutral_by_mol=_neut_map, on_mass_tol_da=0.5, top_fallback=25,
            prefix='c2ms_v3', n_cpu_workers=0,
        )
        del _c2_net
        if _dev53.type == 'cuda':
            _th53.cuda.empty_cache()

        # Load fp_bits for GLACIER-blind DreamsFP-D2-OptA within-formula tiebreaker
        _fp_bits_hits = sorted(_g53.glob(_inp + '/**/fp_bits.npy', recursive=True), key=len)
        _fp_bits = _np53.load(_fp_bits_hits[0]) if _fp_bits_hits else None
        _bit_cache = {}

        def _z_wf(scores, fms):
            _byf = {}
            for _i, _f in enumerate(fms):
                if _f and scores[_i] is not None and _np53.isfinite(scores[_i]):
                    _byf.setdefault(_f, []).append(_i)
            _out = _np53.zeros(len(scores), dtype=_np53.float64)
            for _f, _idxs in _byf.items():
                if len(_idxs) < 2:
                    continue
                _v = _np53.array([scores[_i] for _i in _idxs], dtype=_np53.float64)
                _sd = float(_v.std(ddof=1))
                if _sd > 1e-9:
                    _mu = float(_v.mean())
                    for _i in _idxs:
                        _out[_i] = _np53.clip((scores[_i] - _mu) / _sd, -3.5, 3.5)
            return _out

        _n_cov, _n_bld, _n_chg, _n_t1_chg, _n_prot = 0, 0, 0, 0, 0
        _new_col = []
        for _mid, _sstr in zip(_sub_df['molecule_id'].astype(str), _sub_df['smiles'].astype(str)):
            if _mid not in _meta_by_mid:
                _new_col.append(_sstr)
                continue
            _smis, _fms = _meta_by_mid[_mid]
            _n = len(_smis)
            _pool = _c2_pools[_mid]
            _c2_vals = [float(_pool[f'C{_j}'].get('c2ms_v3_combo', float('nan'))) for _j in range(_n)]
            _zc2 = _z_wf(_c2_vals, _fms)
            _base = _np53.array([-1.5 * _m53.log(_j + 1) for _j in range(_n)], dtype=_np53.float64)
            _is_prot = (_mid in _ext_protected) or (float(_lib_max.get(_mid, 0.0)) >= 0.90)
            if _is_prot:
                _n_prot += 1
            if _has_mh_pos.get(_mid, True):
                _n_cov += 1
                _sc = _base + 0.30 * _zc2
                _k1 = True
            else:
                _n_bld += 1
                _zdr = _np53.zeros(_n, dtype=_np53.float64)
                if _fp_bits is not None and _mid in _dr_map:
                    _zvec = _dr_map[_mid]
                    _dr_raw = []
                    for _smi in _smis:
                        if _smi not in _bit_cache:
                            _bit_cache[_smi] = compute_fpnet_bits(_smi, _fp_bits)
                        _b = _bit_cache[_smi]
                        _dr_raw.append(float(_b @ _zvec) if _b is not None else float('nan'))
                    _zdr = _z_wf(_dr_raw, _fms)
                _sc = _base + 0.80 * _zc2 + 0.35 * _zdr
                _k1 = _is_prot  # keep1=False on non-protected GLACIER-blind molecules!
            if _k1 and _n > 1:
                _ord = [0] + list(1 + _np53.argsort(-_sc[1:], kind='stable'))
            else:
                _ord = list(_np53.argsort(-_sc, kind='stable'))
            _reordered = [_smis[_i] for _i in _ord]
            if _reordered != _smis:
                _n_chg += 1
                if _reordered[0] != _smis[0]:
                    _n_t1_chg += 1
            _new_col.append(';'.join(_reordered))

        _sub_df['smiles'] = _new_col
        _tmp_sub = _c53_work / 'submission_v91_tmp.csv'
        _sub_df.to_csv(_tmp_sub, index=False)
        _os53.replace(_tmp_sub, _c53_sub)
        _c53_audit.update(
            status='applied', device=str(_dev53), active=len(_meta_by_mid),
            glacier_covered=_n_cov, glacier_blind=_n_bld, protected=_n_prot,
            changed_lists=_n_chg, top1_changed=_n_t1_chg, elapsed_s=round(_t53.time() - _c53_t0, 1),
        )
except Exception as _e53:
    import traceback as _tb53
    _tb53.print_exc()
    _c53_audit.update(status='failed_closed_kept_parent', error=repr(_e53), elapsed_s=round(_t53.time() - _c53_t0, 1))
    if not _c53_is_rerun:
        raise

(_c53_work / 'c2ms_v91_audit.json').write_text(_j53.dumps(_c53_audit, indent=1), encoding='utf-8')
print('[c2ms-v91]', _j53.dumps(_c53_audit), flush=True)

# ── Final Submission Integrity Audit (always runs!) ──
_f_df = _pd53.read_csv(_c53_sub, dtype=str, keep_default_na=False)
_n_null = int((_f_df['smiles'].str.strip() == '').sum())
_lens = [len([x for x in s.split(';') if x]) for s in _f_df['smiles']]
from rdkit import Chem as _ChF, RDLogger as _RLF
_RLF.DisableLog('rdApp.*')
_t1_ok = sum(1 for s in _f_df['smiles'] if s and _ChF.MolFromSmiles(s.split(';')[0]) is not None)
print(
    f'[FINAL-AUDIT] submission.csv rows={len(_f_df)} unique_mids={_f_df["molecule_id"].nunique()} '
    f'empty={_n_null} cands(min/med/max)={min(_lens)}/{int(_np53.median(_lens))}/{max(_lens)} '
    f'top1_valid={_t1_ok}/{len(_f_df)} ({100.0*_t1_ok/max(len(_f_df),1):.1f}%) '
    f'session_h={(_t53.time()-_c53_nb_t0)/3600.0:.2f}h',
    flush=True,
)
assert len(_f_df) == _f_df['molecule_id'].nunique() and _n_null == 0 and _t1_ok == len(_f_df), 'Final submission integrity check failed!'
"""


def main():
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 53, f"Expected 53 cells in pub_0512_ishan, got {len(cells)}"

    # Patch Cells 0, 2, 26, 30, 52
    _set_src(cells[0], CELL_0_MD)
    _set_src(cells[2], patch_cell2_config(_src(cells[2])))
    _set_src(cells[26], patch_cell26_extlib(_src(cells[26])))
    _set_src(cells[30], patch_cell30_fr325(_src(cells[30])))
    _set_src(cells[52], patch_cell52_vt0(_src(cells[52])))

    # Trim static Tufte simulation figure cells 42..50 to stay well under Kaggle's 1024 KB upload limit
    # Keep 0..41 + 51..52 + NEW Cell 53!
    new_cell53 = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": CELL_53_CODE.splitlines(keepends=True),
    }
    nb["cells"] = cells[:42] + cells[51:] + [new_cell53]

    # Compile-check EVERY code cell!
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile(_src(c), f"cell_{i}", "exec")
    print(f"All {sum(c['cell_type']=='code' for c in nb['cells'])} code cells compiled cleanly!")

    # Write notebook & metadata
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    sz_kb = OUT_NB.stat().st_size / 1024.0
    print(f"Wrote {OUT_NB} ({sz_kb:.1f} KB, {len(nb['cells'])} cells)")
    assert sz_kb < 1020.0, f"Notebook exceeds Kaggle 1024 KB limit: {sz_kb:.1f} KB!"

    meta = {
        "id": "thomasjones98/casmi-2026-route-2-hybrid-ladder",
        "title": "CASMI 2026 Route 2 Hybrid Ladder",
        "code_file": "casmi-2026-route-2-hybrid-ladder.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": [],
        "dataset_sources": [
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
            "metric/rdkit-2026-3-3-wheel",
            "ahmedberatozer/casmi26-dreamsfp-d2",
            "thomasjones98/casmi26-open-ms2-clean",
            "thomasjones98/casmi26-opta-weights",
            "thomasjones98/casmi26-v91-c2ms-code",
        ],
        "kernel_sources": [
            "popwenman/casmi26-scorer-train-v80",
        ],
        "competition_sources": [
            "enveda-CASMI26-molecule-id-mass-spectra",
        ],
        "model_sources": [],
    }
    # Hard Option-A ban assertion on metadata
    meta_txt = json.dumps(meta, indent=2)
    for banned in ("extlib2", "casmi26-vtlp", "catalogue-experiment-saner", "spec2mol"):
        assert banned not in meta_txt.lower(), f"BANNED dataset leaked into metadata: {banned}"
    OUT_META.write_text(meta_txt, encoding="utf-8")
    print(f"Wrote {OUT_META} (ds={len(meta['dataset_sources'])}, ks={len(meta['kernel_sources'])}, 0 banned assets!)")


if __name__ == "__main__":
    main()
