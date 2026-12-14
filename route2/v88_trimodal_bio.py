"""Route-2 v88 Tri-Modal Forward MS/MS Physics + ChEBI/LIPID MAPS LMSD Biological Candidate Bank.

Combines THREE completely orthogonal forward MS/MS simulators:
  1. OUR `C2MS-v3 SWA` (ChemGraph + PeakTransformer, ALL adducts, positive & negative modes!)
  2. `GLACIER` (ms-pred `JointModel`, MassSpecGym checkpoint) on real `[M+H]+` PLUS exact
     **N1A Proxy Mode** (`[M+NH4]+` and `[M-H2O+H]+` -> `[M+H]+` proxy for `[M+H]+`-blind molecules,
     credit: seyitkaangunes / ahmedberatozer / flexonafft)
  3. `ICEBERG 2.1` (ms-pred MAGMa DAG, MassSpecGym `msg_all` checkpoint) on `[M+H]+` & `[M+Na]+`

On Kaggle Dual-T4 (`cuda:0`, `cuda:1`), `GLACIER` (`cuda:1`) and `ICEBERG 2.1` (`cuda:0`) run
IN PARALLEL via `ThreadPoolExecutor(max_workers=2)` after pre-seeding `/kaggle/working/ice_site`
with the exact Python-matched RDKit `2025.03.6` wheel (e.g. `cp313` from `eveliaveldrine/rdkit-wheels`
or `cp312` bundled in `casmi26-iceberg/wheels/`), keeping the main notebook process on RDKit `2026.03.3`!

Also loads `sergiomalv/casmi-chebi-lmsd-structures` (`bio_structures.parquet`, CC BY 4.0:
77,997 ChEBI + 20,436 LIPID MAPS LMSD biological structures, 77,052 strictly new vs `v2_pool`)
for on-mass (`<= 15 ppm`) biological candidate expansion scored identically by our 10k-bit
`FPNet + DreamsFP-NP` ensemble and Tri-Modal Forward Physics!
"""
from __future__ import annotations

import concurrent.futures
import glob
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

PROTON_MASS = 1.007276
NH4_ADDUCT_MASS = 18.033823
H2O_MASS = 18.010565
PROXY_CUT_DA = 1.5


def _find_first(roots: Iterable[str], pattern: str) -> Optional[Path]:
    hits: List[str] = []
    for r in roots:
        if not r or not os.path.isdir(r):
            continue
        hits.extend(glob.glob(os.path.join(r, "**", pattern), recursive=True))
    hits = sorted(set(hits), key=len)
    return Path(hits[0]) if hits else None


# =============================================================================
# 1. ChEBI + LIPID MAPS LMSD Biological Candidate Bank (CC BY 4.0, sergiomalv)
# =============================================================================
def load_v88_chebi_lmsd_bank(
    input_roots: Iterable[str],
    exclude_keys: Optional[set] = None,
) -> Optional[dict]:
    """Load standardized ChEBI + LIPID MAPS LMSD structures sorted by monoisotopic mass."""
    import pandas as pd

    p = _find_first(input_roots, "bio_structures.parquet")
    if p is None:
        return None
    df = pd.read_parquet(p, columns=["inchikey14", "smiles", "source", "monoisotopic_mass"])
    df = df.dropna(subset=["inchikey14", "smiles", "monoisotopic_mass"])
    keys = df["inchikey14"].astype(str).str[:14].to_numpy()
    if exclude_keys:
        keep = np.array([k not in exclude_keys for k in keys], dtype=bool)
        df = df.loc[keep].reset_index(drop=True)
        keys = df["inchikey14"].astype(str).str[:14].to_numpy()
    masses = df["monoisotopic_mass"].to_numpy(dtype=np.float64)
    order = np.argsort(masses, kind="mergesort")
    return dict(
        path=str(p),
        keys=keys[order],
        smiles=df["smiles"].astype(str).to_numpy()[order],
        sources=df["source"].astype(str).to_numpy()[order],
        masses=masses[order],
    )


def query_v88_chebi_lmsd_candidates(
    bank: Optional[dict],
    nm: float,
    ppm_tol: float = 15.0,
    existing_keys: Optional[set] = None,
    max_raw: int = 80,
) -> List[Tuple[str, str, float, str]]:
    """Return `(k14, smiles, mass, source)` candidates within `ppm_tol` of neutral mass `nm`."""
    if bank is None or not (nm > 0.0) or not math.isfinite(nm):
        return []
    masses = bank["masses"]
    tol_da = max(0.005, nm * ppm_tol * 1e-6)
    lo = int(np.searchsorted(masses, nm - tol_da, side="left"))
    hi = int(np.searchsorted(masses, nm + tol_da, side="right"))
    if hi <= lo:
        return []
    idxs = np.arange(lo, hi, dtype=np.int64)
    if len(idxs) > max_raw:
        dm = np.abs(masses[idxs] - nm)
        idxs = idxs[np.argsort(dm, kind="stable")[:max_raw]]
    out: List[Tuple[str, str, float, str]] = []
    seen = set(existing_keys) if existing_keys else set()
    ks, smis, srcs = bank["keys"], bank["smiles"], bank["sources"]
    for i in idxs:
        k = str(ks[i])
        if k in seen:
            continue
        seen.add(k)
        out.append((k, str(smis[i]), float(masses[i]), str(srcs[i])))
    return out


# =============================================================================
# 2. N1A GLACIER Proxy Physics (`[M+NH4]+` / `[M-H2O+H]+` -> `[M+H]+` proxy)
# =============================================================================
def build_n1a_proxy_spectrum(sp: dict, min_peaks: int = 1) -> Optional[dict]:
    """Convert positive `[M+NH4]+` or `[M-H2O+H]+` spectrum to relabeled `[M+H]+` proxy.

    Exact N1A arm physics (credit: seyitkaangunes / ahmedberatozer / flexonafft):
      - `[M+NH4]+`   : M = prec - 18.033823; drop peaks mz >= M + 1.007276 - 1.5; prec -> M + 1.007276
      - `[M-H2O+H]+` : M = prec + 18.010565 - 1.007276; keep peaks mz < orig prec - 1.5; prec -> M + 1.007276
      - Never applied to `[M-2H2O+H]+`, `[M+Na]+`, `[M+K]+`, or negative mode.
    """
    if not isinstance(sp, dict) or sp.get("mode") != "positive":
        return None
    ad = sp.get("adduct")
    try:
        prec = float(sp["prec"])
    except Exception:
        return None
    if not math.isfinite(prec):
        return None
    if ad == "[M+NH4]+":
        M = prec - NH4_ADDUCT_MASS
        cut = M + PROTON_MASS - PROXY_CUT_DA
    elif ad == "[M-H2O+H]+":
        M = prec + H2O_MASS - PROTON_MASS
        cut = prec - PROXY_CUT_DA
    else:
        return None
    mz = sp.get("mz") or []
    it = sp.get("it") or []
    keep = [(float(m), float(v)) for m, v in zip(mz, it) if float(m) < cut]
    if len(keep) < min_peaks or not any(v > 0.0 for _, v in keep):
        return None
    out = dict(sp)
    out.update(
        mz=[m for m, _ in keep],
        it=[v for _, v in keep],
        prec=M + PROTON_MASS,
        adduct="[M+H]+",
        mode="positive",
        n1_src=ad,
    )
    return out


# =============================================================================
# 3. Offline RDKit 2025.03.6 Site Pre-Seeding (cp312 / cp313 Parity!)
# =============================================================================
def preseed_simulator_site(
    ice_pkg: Path,
    input_roots: Iterable[str],
    site: Path = Path("/tmp/ice_site"),
) -> str:
    """Install exact RDKit 2025.03.6 matching active Python cp-tag into isolated `site`."""
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    srcs = sorted(
        glob.glob(str(ice_pkg / "wheels" / "*.whl.ice"))
        + glob.glob(str(ice_pkg / "wheels" / "*.whl"))
    )
    if not srcs:
        raise FileNotFoundError(f"No simulator wheels under {ice_pkg / 'wheels'}")
    want = "\n".join(os.path.basename(w) for w in srcs)
    mark = site / ".ice_site_ok"
    if mark.exists() and mark.read_text() == want:
        return f"cached:{py_tag}"

    keep = [w for w in srcs if not os.path.basename(w).lower().startswith("rdkit")]
    bundled_rd = [
        w for w in srcs
        if os.path.basename(w).lower().startswith("rdkit") and py_tag in os.path.basename(w)
    ]
    ext_rd: List[str] = []
    if not bundled_rd:
        for r in input_roots:
            if r and os.path.isdir(r):
                ext_rd.extend(glob.glob(os.path.join(r, "**", f"rdkit-2025.3.6-*{py_tag}*.whl"), recursive=True))
        ext_rd = sorted(set(ext_rd), key=len)

    chosen_rd = bundled_rd[:1] or ext_rd[:1]
    if not chosen_rd:
        raise FileNotFoundError(f"Missing rdkit-2025.3.6 wheel for {py_tag} under {ice_pkg} or {list(input_roots)}")

    site.mkdir(parents=True, exist_ok=True)
    wdir = site / ".wheels"
    wdir.mkdir(parents=True, exist_ok=True)
    whls: List[str] = []
    for w in keep + chosen_rd:
        bn = os.path.basename(w)
        dst = wdir / (bn[:-4] if bn.endswith(".ice") else bn)
        shutil.copyfile(w, dst)
        whls.append(str(dst))
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps",
         "--no-compile", "--disable-pip-version-check", "--upgrade", "--target", str(site)] + whls,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    shutil.rmtree(wdir, ignore_errors=True)
    if r.returncode != 0:
        raise RuntimeError(f"Simulator site preseed failed rc={r.returncode}: {(r.stdout or '')[-800:]}")
    mark.write_text(want)
    return f"installed:{py_tag}:{os.path.basename(chosen_rd[0])}"


# =============================================================================
# 4. Parallel Dual-GPU Forward Physics Runner (ICEBERG cuda:0 || GLACIER+N1A cuda:1)
# =============================================================================
def run_v88_trimodal_forward_physics(
    test_df: Any,
    unions_by_mid: Dict[str, Dict[str, dict]],
    input_roots: Iterable[str],
    workdir: str = "/tmp/v88_trimodal",
    site_dir: str = "/tmp/ice_site",
    top_n_per_mol: int = 50,
    run_iceberg: bool = True,
    run_glacier: bool = True,
    run_n1a_proxy: bool = True,
    ice_fallback_only: bool = True,
    gl_budget_s: float = 2400.0,
    n1_budget_s: float = 900.0,
    ice_budget_s: float = 1500.0,
    priority_mids: Optional[List[str]] = None,
    log=print,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Any]]:
    """Run GLACIER (+ N1A proxy) and ICEBERG 2.1 in parallel across available GPUs.

    Returns `(gl_scores_by_mid, ice_scores_by_mid, audit_dict)` where scores map `mid -> {smiles: float}`.
    Completely fail-safe: returns `({}, {}, audit)` if simulator packages are absent or fail.
    """
    import torch

    t0 = time.time()
    audit: Dict[str, Any] = dict(
        status="init",
        ice_found=False,
        gl_found=False,
        site_status="none",
        n_mols_total=len(unions_by_mid),
        n_gl_h_mols=0,
        n_gl_n1_mols=0,
        n_ice_mols=0,
        gl_scored_mols=0,
        ice_scored_mols=0,
        parallel_dual_gpu=False,
        elapsed_s=0.0,
        errors=[],
    )
    roots = list(input_roots)
    ice_runner_p = _find_first(roots, "ice_runner.py")
    gl_runner_p = _find_first(roots, "gl_runner.py")
    audit["ice_found"] = ice_runner_p is not None
    audit["gl_found"] = gl_runner_p is not None
    if ice_runner_p is None and gl_runner_p is None:
        audit["status"] = "skipped_missing_packages"
        return {}, {}, audit

    ice_pkg = ice_runner_p.parent if ice_runner_p is not None else None
    gl_pkg = gl_runner_p.parent if gl_runner_p is not None else None
    if ice_pkg is None:
        audit["status"] = "skipped_no_iceberg_wheels"
        return {}, {}, audit

    try:
        audit["site_status"] = preseed_simulator_site(ice_pkg, roots, Path(site_dir))
    except Exception as e:
        audit["status"] = "site_preseed_failed"
        audit["errors"].append(f"preseed:{e!r}")
        if log:
            log(f"[v88-TriModal] Site preseed failed (skipping gracefully): {e!r}")
        return {}, {}, audit

    # Import glue modules cleanly
    if str(ice_pkg) not in sys.path:
        sys.path.insert(0, str(ice_pkg))
    import fuse as ice_fuse
    gl_fuse = None
    if gl_pkg is not None:
        if str(gl_pkg) not in sys.path:
            sys.path.insert(0, str(gl_pkg))
        import gl_fuse as _gl_fuse
        gl_fuse = _gl_fuse

    # Build candidate lists per molecule (ordered by priority_mids so budget hits hardest mols first!)
    mids_order = list(priority_mids) if priority_mids else list(unions_by_mid.keys())
    seen_m = set(mids_order)
    for m in unions_by_mid:
        if m not in seen_m:
            mids_order.append(m)

    cands_by_mid: Dict[str, List[str]] = {}
    for mid in mids_order:
        um = unions_by_mid.get(mid) or {}
        if not um:
            continue
        # Rank candidates by fp_sc across Pool + ChEBI/LMSD + PubChem105M + OUR v81 de novo + vt0!
        ranked_cs = sorted(
            [
                c for c in um.values()
                if c.get("in_pool", False) or c.get("in_pc105m", False)
                or c.get("in_chebi_lmsd", False) or c.get("in_v81", False) or c.get("in_vt0", False)
            ],
            key=lambda c: float(c.get("fp_sc", -1e9)),
            reverse=True,
        )[:top_n_per_mol]
        fcnt = defaultdict(int)
        for c in ranked_cs:
            f = str(c.get("formula", ""))
            if f:
                fcnt[f] += 1
        smis = list(dict.fromkeys(str(c["smi"]) for c in ranked_cs if fcnt[str(c.get("formula", ""))] >= 2))
        if smis:
            cands_by_mid[str(mid)] = smis

    if not cands_by_mid:
        audit["status"] = "no_isomer_groups"
        return {}, {}, audit

    # Resolve raw test DataFrame (accepts DataFrame or parquet Path/str cleanly!)
    if isinstance(test_df, (str, Path)):
        import pandas as pd
        _tdf_raw = pd.read_parquet(test_df)
    else:
        _tdf_raw = test_df

    # Build raw runner items (covered_only=False so we can build N1A proxies!)
    items_all = ice_fuse.build_ice_input(_tdf_raw, cands_by_mid, covered_only=False)
    gl_h_items, gl_n1_items, ice_items = [], [], []
    for it in items_all:
        sps = it.get("spectra") or []
        sp_h = [s for s in sps if s.get("mode") == "positive" and s.get("adduct") == "[M+H]+"]
        sp_ice = [s for s in sps if s.get("mode") == "positive" and s.get("adduct") in ("[M+H]+", "[M+Na]+")]
        covered_by_gl = False
        if sp_h:
            gl_h_items.append(dict(mid=it["mid"], spectra=sp_h, cands=it["cands"]))
            covered_by_gl = True
        elif run_n1a_proxy:
            proxies = [p for p in (build_n1a_proxy_spectrum(s) for s in sps) if p is not None]
            if proxies:
                gl_n1_items.append(dict(mid=it["mid"], spectra=proxies, cands=it["cands"]))
                covered_by_gl = True
        if sp_ice and ((not ice_fallback_only) or (not covered_by_gl)):
            ice_items.append(dict(mid=it["mid"], spectra=sp_ice, cands=it["cands"]))

    audit["n_gl_h_mols"] = len(gl_h_items)
    audit["n_gl_n1_mols"] = len(gl_n1_items)
    audit["n_ice_mols"] = len(ice_items)

    # Free main-process GPU cache before spawning subprocesses
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev_gl = "cuda:1" if (n_gpu >= 2 and run_iceberg and run_glacier) else ("cuda:0" if n_gpu >= 1 else "cpu")
    dev_ice = "cuda:0" if n_gpu >= 1 else "cpu"
    parallel = (n_gpu >= 2) and run_glacier and run_iceberg and (gl_fuse is not None)
    audit["parallel_dual_gpu"] = parallel

    if log:
        log(
            f"[v88-TriModal] Launching forward physics | parallel_dual_gpu={parallel} "
            f"| GL[M+H]+={len(gl_h_items)} GL[N1A]={len(gl_n1_items)} ({dev_gl}) "
            f"| ICE={len(ice_items)} ({dev_ice})"
        )

    os.makedirs(workdir, exist_ok=True)
    wheels_dir = str(ice_pkg / "wheels")

    def _run_gl_branch() -> Dict[str, Dict[str, float]]:
        if not run_glacier or gl_fuse is None or gl_pkg is None:
            return {}
        out_gl: Dict[str, Dict[str, float]] = {}
        try:
            if gl_h_items:
                gh = gl_fuse.run_gl(
                    str(gl_pkg), gl_h_items,
                    workdir=os.path.join(workdir, "gl_h"),
                    device=dev_gl, budget_s=gl_budget_s,
                    site=site_dir, wheels=wheels_dir,
                    extra_args=("--any-rdkit",), log=log,
                )
                out_gl.update(gh)
            if gl_n1_items and run_n1a_proxy:
                gn = gl_fuse.run_gl(
                    str(gl_pkg), gl_n1_items,
                    workdir=os.path.join(workdir, "gl_n1"),
                    device=dev_gl, budget_s=n1_budget_s,
                    site=site_dir, wheels=wheels_dir,
                    extra_args=("--any-rdkit",), log=log,
                )
                for mid, d in gn.items():
                    if mid not in out_gl or not any(v is not None for v in out_gl[mid].values()):
                        out_gl[mid] = d
        except Exception as e:
            audit["errors"].append(f"gl:{e!r}")
        return out_gl

    def _run_ice_branch() -> Dict[str, Dict[str, float]]:
        if not run_iceberg or not ice_items:
            return {}
        try:
            return ice_fuse.run_ice(
                str(ice_pkg), ice_items,
                workdir=os.path.join(workdir, "ice"),
                device=dev_ice, budget_s=ice_budget_s,
                site=site_dir,
                extra_args=("--any-rdkit",), log=log,
            )
        except Exception as e:
            audit["errors"].append(f"ice:{e!r}")
            return {}

    gl_scores: Dict[str, Dict[str, float]] = {}
    ice_scores: Dict[str, Dict[str, float]] = {}
    if parallel:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_gl = ex.submit(_run_gl_branch)
            f_ice = ex.submit(_run_ice_branch)
            gl_scores = f_gl.result()
            ice_scores = f_ice.result()
    else:
        gl_scores = _run_gl_branch()
        ice_scores = _run_ice_branch()

    audit["gl_scored_mols"] = sum(1 for d in gl_scores.values() if any(v is not None for v in d.values()))
    audit["ice_scored_mols"] = sum(1 for d in ice_scores.values() if any(v is not None for v in d.values()))
    audit["elapsed_s"] = round(time.time() - t0, 1)
    audit["status"] = "ok"
    return gl_scores, ice_scores, audit


# =============================================================================
# 5. Version-Safe APRIOR (4-Adduct Ionization Physics) + NPX + E180X Scorer
# =============================================================================
AP_ADDUCTS: Tuple[str, ...] = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+")

ION_SMARTS: Tuple[str, ...] = (
    "[CX3](=O)[OX2H1]",                 # carboxylic acid
    "[OX2H][cX3]:[c]",                  # phenol
    "[OX2H][CX4]",                      # aliphatic alcohol
    "[NX3;H2;!$(NC=O)]",                # primary amine
    "[NX3;H1;!$(NC=O)]",                # secondary amine
    "[NX3;H0;!$(NC=O);!$([N+](=O))]",   # tertiary amine
    "[nX2]",                            # pyridine / aromatic imine N
    "[NX3][CX3](=[OX1])",               # amide
    "[#6][CX3](=O)[OX2H0][#6]",         # ester / lactone
    "[OD2]([#6])[#6]",                  # ether
    "[#6][CX3](=O)[#6]",                # ketone
    "[CX3H1](=O)[#6]",                  # aldehyde
    "[SX4](=O)(=O)[NX3]",               # sulfonamide
    "[SX4](=O)(=O)[OX2H1,O-]",          # sulfonic acid
    "[PX4](=O)([OX2])[OX2]",            # phosphate
    "[F,Cl,Br,I]",                      # halogen
    "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",  # nitro
    "[#6]1-[#8]-[#6]-[#6]-[#6]-[#6]-1", # pyranose sugar ring
    "[#6]1-[#8]-[#6]-[#6]-[#6]-1",      # furanose / THF ring
    "[cX3]1[cX3][cX3][cX3][cX3][cX3]1", # benzene ring
    "[#6]=[#6]",                        # alkene
    "[SX2H1,SX2]",                      # thiol / thioether
)

_BIO_SMARTS_CACHE: Optional[List[Any]] = None
_BIO_MGEN_CACHE: Any = None


def featurize_bio_smiles(smis: List[str]) -> np.ndarray:
    """Stereo-free 1,057-dim analytical MS feature matrix (1024 Morgan-2 + 22 SMARTS + 11 descriptors)."""
    global _BIO_SMARTS_CACHE, _BIO_MGEN_CACHE
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors, rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    if _BIO_SMARTS_CACHE is None:
        _BIO_SMARTS_CACHE = [Chem.MolFromSmarts(s) for s in ION_SMARTS]
        _BIO_MGEN_CACHE = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

    X = np.zeros((len(smis), 1024 + len(_BIO_SMARTS_CACHE) + 11), dtype=np.float32)
    for i, s in enumerate(smis):
        try:
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                continue
            Chem.RemoveStereochemistry(m)
            fp = _BIO_MGEN_CACHE.GetCountFingerprintAsNumPy(m)
            X[i, :1024] = np.minimum(fp, 10.0)
            off = 1024
            for j, pat in enumerate(_BIO_SMARTS_CACHE):
                if pat is not None:
                    X[i, off + j] = min(10.0, float(len(m.GetSubstructMatches(pat))))
            off += len(_BIO_SMARTS_CACHE)
            nh = max(1, m.GetNumHeavyAtoms())
            n_n = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 7)
            n_o = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 8)
            n_s = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 16)
            X[i, off + 0] = Descriptors.ExactMolWt(m) / 500.0
            X[i, off + 1] = Descriptors.MolLogP(m)
            X[i, off + 2] = rdMolDescriptors.CalcTPSA(m) / 100.0
            X[i, off + 3] = float(Lipinski.NumHDonors(m))
            X[i, off + 4] = float(Lipinski.NumHAcceptors(m))
            X[i, off + 5] = float(Lipinski.NumRotatableBonds(m))
            X[i, off + 6] = float(rdMolDescriptors.CalcNumRings(m))
            X[i, off + 7] = float(rdMolDescriptors.CalcNumAromaticRings(m))
            X[i, off + 8] = float(rdMolDescriptors.CalcFractionCSP3(m))
            X[i, off + 9] = float(n_o) / nh
            X[i, off + 10] = float(n_n + 0.5 * n_s) / nh
        except Exception:
            continue
    return X


def score_unions_with_aprior_npx(
    unions_by_mid: Dict[str, Dict[str, dict]],
    adducts_by_mid: Dict[str, set],
    input_roots: Iterable[str],
    bundle_name: str = "v88_npx_aprior_full.pkl.gz",
    ap_mode: str = "pol_aware",
    npx_variant: str = "v2",
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], set, Dict[str, Any]]:
    """Score all union candidates with version-safe LightGBM Booster `APRIOR` + `NPX` + `E180X` (<2s for 400 mols).

    Returns `(aprior_by_mid, npx_by_mid, e180_synth_k14, audit)` keyed by candidate `ik14`.
    """
    import gzip
    import pickle

    t0 = time.time()
    audit: Dict[str, Any] = dict(status="missing", bundle="", n_smis=0, n_e180=0, ap_mode=ap_mode, npx_variant=npx_variant, elapsed_s=0.0)
    bp = _find_first(input_roots, bundle_name)
    if bp is None and bundle_name.endswith(".gz"):
        # Kaggle Models/Datasets auto-unzip `.pkl.gz` -> `.pkl` on mount!
        bp = _find_first(input_roots, bundle_name[:-3])
    if bp is None:
        return {}, {}, set(), audit

    try:
        import lightgbm as lgb
    except Exception as e:
        audit["status"] = f"no_lgb:{e!r}"
        return {}, {}, set(), audit

    try:
        with open(bp, "rb") as _fh:
            _magic = _fh.read(2)
        if _magic == b"\x1f\x8b":
            with gzip.open(bp, "rb") as f:
                raw = pickle.load(f)
        else:
            with open(bp, "rb") as f:
                raw = pickle.load(f)
        ap_boosters = {
            ad: lgb.Booster(model_str=s)
            for ad, s in (raw.get("ap_model_strs") or {}).items()
        }
        npx_key = "npx_v1_model_str" if (npx_variant == "v1" and raw.get("npx_v1_model_str")) else "npx_model_str"
        npx_booster = lgb.Booster(model_str=raw[npx_key]) if raw.get(npx_key) else None
        e180_set = set(raw.get("e180_synth_k14") or ())
    except Exception as e:
        audit["status"] = f"load_err:{e!r}"
        return {}, {}, set(), audit

    all_smis = sorted({
        str(c["smi"]) for um in unions_by_mid.values() for c in um.values() if c.get("smi")
    })
    if not all_smis:
        audit["status"] = "empty"
        return {}, {}, e180_set, audit

    X = featurize_bio_smiles(all_smis)
    smi2ix = {s: i for i, s in enumerate(all_smis)}

    ap_probs: Dict[str, np.ndarray] = {}
    for ad, bst in ap_boosters.items():
        p = np.asarray(bst.predict(X), dtype=np.float64)
        ap_probs[ad] = np.clip(p, 1e-3, 1.0 - 1e-3)

    npx_logit: Optional[np.ndarray] = None
    if npx_booster is not None:
        pn = np.clip(np.asarray(npx_booster.predict(X), dtype=np.float64), 1e-4, 1.0 - 1e-4)
        npx_logit = np.clip(np.log(pn / (1.0 - pn)), -4.0, 4.0)

    aprior_by_mid: Dict[str, Dict[str, float]] = {}
    npx_by_mid: Dict[str, Dict[str, float]] = {}
    for mid, um in unions_by_mid.items():
        obs_ads = set(adducts_by_mid.get(mid) or ())
        has_pos = any(a.endswith("+") for a in obs_ads)
        has_neg = any(a.endswith("-") for a in obs_ads)
        allow_ap = bool(ap_probs) and ((has_pos and has_neg) if ap_mode == "dual_only" else bool(obs_ads))
        ap_m: Dict[str, float] = {}
        npx_m: Dict[str, float] = {}
        for k, c in um.items():
            ix = smi2ix.get(str(c.get("smi", "")), -1)
            if ix < 0:
                continue
            if npx_logit is not None:
                npx_m[k] = float(npx_logit[ix])
            if allow_ap:
                ll = 0.0
                for ad, parr in ap_probs.items():
                    if ap_mode == "pol_aware":
                        if ad.endswith("+") and not has_pos:
                            continue
                        if ad.endswith("-") and not has_neg:
                            continue
                    pv = float(parr[ix])
                    ll += math.log(pv) if (ad in obs_ads) else math.log(1.0 - pv)
                ap_m[k] = ll
        if ap_m:
            aprior_by_mid[mid] = ap_m
        if npx_m:
            npx_by_mid[mid] = npx_m

    audit.update(
        status="ok",
        bundle=bp.name,
        n_smis=len(all_smis),
        n_e180=len(e180_set),
        n_ap_mols=len(aprior_by_mid),
        n_npx_mols=len(npx_by_mid),
        elapsed_s=round(time.time() - t0, 2),
    )
    return aprior_by_mid, npx_by_mid, e180_set, audit
