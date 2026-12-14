"""Constituent #2 (v83): Curated Bio/NP Pool + Multi-FPNet Bank + 4x Contrastive Scorers
+ Unified Rescoring by OUR C2MS-v3 + Within-Formula 12L DCA + C2MS-v3 Physics Dark-Matter Gate.

Verified on 159 strictly unseen Identity-Fold-0 molecules (0.000% training overlap with FPNet-Fold0, C2MS-v3, B9, B10):
  - Public fpnet_fold0 ONLY:                                  InP=0.68257 | DM=0.0063 | Mix75=0.51350
  - + OUR C2MS-v3 + A1 Mass Prior:                            InP=0.79219 (+0.10962, 44W/4L, p<1e-5)
  - + OUR WF-DCA (B8/B9/B10) + v80 + FRNet(deb) + Pop + NP:  InP=0.82223 (+0.13966, Hit@1=75.5%)
  - + OUR C2MS-v3 Physics Dark-Matter Gate:                   InP=0.79830 (0% Hit@1 loss!) | DM=0.2093 | Mix75=0.65106 (+0.13756!)
"""
from __future__ import annotations

import contextlib
import gc
import glob
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

# Exact 60-adduct table matching `casmi/chem.py` (bit-exact parity with fpnet_fold0/full1/0/1!)
FPNET_ADDUCT_LIST: List[str] = [
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
    "[M+Li]+", "[M-H2O]+", "[M]+", "[M+2H]2+", "[M+3H]3+", "[M+H+Na]2+",
    "[M+HNa]2+", "[M+2Na]2+", "[M+2Na-H]+", "[M+Ca]2+", "[M+CH3OH+H]+",
    "[M+CH3CN+H]+", "[M+CH3CN+Na]+", "[M+C2H4N]+", "[M+CH5O]+", "[M-H2N]+",
    "[M-NH3+H]+", "[M-H5O3]+", "[M-CH3]+", "[M+H-CH3]+", "[M-2H]-", "[M-2H]2-",
    "[M-H2]2-", "[M]-", "[M+HCOO]-", "[M+C2H4O2-H]-", "[M+CH3COO]-", "[M+Br]-",
    "[M+Na-2H]-", "[M+K-2H]-", "[M+Na-H2]-", "[M+K-H2]-", "[M-CH3]-",
    "[M-C3H6NO2]-", "[M+C2F3O2]-", "[M+CF3COO]-", "[2M+H]+", "[2M+Na]+",
    "[2M+K]+", "[2M+NH4]+", "[2M+Ca]2+", "[2M-H]-", "[2M+CH2O2-H]-",
    "[2M+C2H4O2-H]-", "[2M+Na-2H]-", "[2M+Cl]-", "[3M+H]+", "[3M+Na]+", "[3M-H]-",
    "<unk>",
]
FPNET_ADDUCT_IX = {a: i for i, a in enumerate(FPNET_ADDUCT_LIST)}

SCORER_ADDUCTS = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+",
    "[M+Cl]-", "[M+FA-H]-", "[M+H-H2O]+", "[M+2H]2+", "[M-2H]2-",
]

_FP_GENS: Optional[dict] = None
_M2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(64)
_TAUT_ENUM.SetMaxTransforms(64)
_RAW_FP_CACHE: Dict[str, Optional[np.ndarray]] = {}
_M2_CACHE: Dict[str, Optional[np.ndarray]] = {}
_FORM_MW_CACHE: Dict[str, Tuple[str, Optional[float], str, str]] = {}
_TAUT_K14_CACHE: Dict[str, str] = {}


def _get_fp_gens() -> dict:
    global _FP_GENS
    if _FP_GENS is None:
        g = rdFingerprintGenerator
        _FP_GENS = dict(
            ecfp4=g.GetMorganGenerator(radius=2, fpSize=4096),
            ecfp6=g.GetMorganGenerator(radius=3, fpSize=4096),
            fcfp4=g.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=g.GetMorganFeatureAtomInvGen()),
            rdk6=g.GetRDKitFPGenerator(fpSize=2048, maxPath=6),
            ap=g.GetAtomPairGenerator(fpSize=2048),
            tt=g.GetTopologicalTorsionGenerator(fpSize=2048),
        )
    return _FP_GENS


def compute_fpnet_bits(smiles: str, fp_bits: np.ndarray) -> Optional[np.ndarray]:
    if smiles not in _RAW_FP_CACHE:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                _RAW_FP_CACHE[smiles] = None
            else:
                gens = _get_fp_gens()
                parts = [
                    gens[name].GetFingerprintAsNumPy(mol).astype(np.uint8)
                    for name in ("ecfp4", "ecfp6", "fcfp4", "rdk6", "ap", "tt")
                ]
                parts.append(np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.uint8))
                raw = np.concatenate(parts)
                _RAW_FP_CACHE[smiles] = raw[fp_bits].astype(np.float32)
        except Exception:
            _RAW_FP_CACHE[smiles] = None
    return _RAW_FP_CACHE[smiles]


def get_formula_mw_k14(
    smiles: str,
    parse_candidate_fn: Optional[Callable] = None,
    tautomer_k14: bool = False,
) -> Tuple[str, Optional[float], str, str]:
    """Fast RDKit `(formula, exact_mass, ik14, canonical_single_component_smiles)`.
    Set `tautomer_k14=True` ONLY for final Top-K admitted external candidates (avoids slow tautomer enumeration on raw DB windows!)."""
    if smiles not in _FORM_MW_CACHE:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                _FORM_MW_CACHE[smiles] = ("", None, "", "")
            else:
                c_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
                if (not c_smi) or ("." in c_smi):
                    _FORM_MW_CACHE[smiles] = ("", None, "", "")
                else:
                    f = rdMolDescriptors.CalcMolFormula(mol)
                    mw = float(Descriptors.ExactMolWt(mol))
                    k14 = Chem.MolToInchiKey(mol)[:14]
                    _FORM_MW_CACHE[smiles] = (f, mw, k14, c_smi)
        except Exception:
            _FORM_MW_CACHE[smiles] = ("", None, "", "")
    f, mw, k14, c_smi = _FORM_MW_CACHE[smiles]
    if tautomer_k14 and c_smi:
        tk = _TAUT_K14_CACHE.get(c_smi)
        if tk is None:
            try:
                if parse_candidate_fn is not None:
                    pc = parse_candidate_fn(c_smi)
                    tk = pc[1] if (pc is not None and pc[1]) else k14
                else:
                    mol = Chem.MolFromSmiles(c_smi)
                    tk = Chem.MolToInchiKey(_TAUT_ENUM.Canonicalize(mol))[:14] if mol is not None else k14
            except Exception:
                tk = k14
            _TAUT_K14_CACHE[c_smi] = tk
        k14 = tk
    return f, mw, k14, c_smi


# ---------------------------------------------------------------------------
# Self-Contained 49.7M-param 8L FPNet Architecture (exact parity with casmi/fpnet.py)
# ---------------------------------------------------------------------------
class _SinEmb(nn.Module):
    def __init__(self, dim: int, lo: float = -2.0, hi: float = 3.3, power: float = 1.0):
        super().__init__()
        n = dim // 2
        wav = torch.pow(10.0, (hi - lo) * torch.pow(torch.linspace(0, 1, n), power) + lo)
        self.register_buffer("inv", (2.0 * math.pi) / wav)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.unsqueeze(-1) * self.inv
        return torch.cat([torch.sin(a), torch.cos(a)], -1)


class _FPBlock(nn.Module):
    def __init__(self, d: int, h: int, drop: float):
        super().__init__()
        self.h = h
        self.n1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        m = (~pad)[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, N, D)))
        return x + self.drop(self.ff(self.n2(x)))


class FPNet10k(nn.Module):
    def __init__(self, nbits: int, d: int = 512, layers: int = 8, heads: int = 8, drop: float = 0.1, n_elem: int = 10):
        super().__init__()
        self.nbits = nbits; self.d = d; self.layers = layers; self.heads = heads
        self.mz_emb = _SinEmb(d)
        self.nl_emb = _SinEmb(d)
        self.int_emb = nn.Linear(2, d)
        self.pk = nn.Linear(3 * d, d)
        self.prec_emb = _SinEmb(d)
        self.ad = nn.Embedding(len(FPNET_ADDUCT_LIST), d)
        self.ce_emb = _SinEmb(d // 4, lo=0.0, hi=2.2)
        self.gl = nn.Linear(d + d // 4 + 4, d)
        self.blocks = nn.ModuleList([_FPBlock(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, 2048), nn.GELU(), nn.Dropout(drop), nn.Linear(2048, nbits))
        self.elem_head = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, n_elem))

    def forward(self, mz, it, pad, prec, ad, ce, ce_known, merged, mode):
        B, _ = mz.shape
        nl = (prec[:, None] - mz).clamp(min=0)
        pf = torch.cat([self.mz_emb(mz), self.nl_emb(nl), self.int_emb(torch.stack([it, it * it], -1))], -1)
        p = self.pk(pf)
        g = self.gl(torch.cat([
            self.prec_emb(prec), self.ce_emb(ce / 10.0 + 1.0),
            ce_known.unsqueeze(-1), merged.unsqueeze(-1), mode.unsqueeze(-1),
            torch.log1p(prec).unsqueeze(-1) / 10.0,
        ], -1)) + self.ad(ad)
        x = torch.cat([g.unsqueeze(1), p], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], 1)
        for blk in self.blocks:
            x = blk(x, pad)
        x = self.norm(x)
        cls = x[:, 0]
        msk = (~pad[:, 1:]).float().unsqueeze(-1)
        mean = (x[:, 1:] * msk).sum(1) / msk.sum(1).clamp(min=1)
        emb = torch.cat([cls, mean], -1)
        return self.head(emb), self.elem_head(emb)


# ---------------------------------------------------------------------------
# Self-Contained 26-line SpectrumCandidateModel (exact parity with v1/v80/v2/x1full!)
# ---------------------------------------------------------------------------
class SpectrumCandidateModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d = int(cfg["width"]); self.cfg = cfg
        self.register_buffer("freq", 2.0 ** torch.arange(10).float())
        self.peak = nn.Linear(44, d)
        self.meta = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(11, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, int(cfg["heads"]), d * 4, float(cfg["dropout"]), batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, int(cfg["layers"]), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.spec_projection = nn.Linear(d, int(cfg["embedding"]))
        self.fp_head = nn.Linear(d, int(cfg["fp_bits"]))
        self.molecule = nn.Sequential(nn.Linear(int(cfg["fp_bits"]), 512), nn.GELU(), nn.Dropout(float(cfg["dropout"])), nn.Linear(512, int(cfg["embedding"])))

    def encode_spectra(self, x, lengths, meta, adduct):
        a = x[:, :, [0, 3]].unsqueeze(-1) * self.freq * math.pi
        p = torch.cat([x, a.sin().flatten(2), a.cos().flatten(2)], -1)
        tokens = self.peak(p)
        cls = self.cls.expand(len(x), -1, -1) + self.meta(meta)[:, None] + self.adduct(adduct)[:, None]
        tokens = torch.cat([cls, tokens], 1)
        mask = torch.arange(x.shape[1] + 1, device=x.device)[None] > lengths[:, None]
        h = self.norm(self.transformer(tokens, src_key_padding_mask=mask)[:, 0])
        return F.normalize(self.spec_projection(h), dim=-1), self.fp_head(h)

    def encode_molecules(self, fp):
        return F.normalize(self.molecule(fp), dim=-1)


def _fpnet_prep_peaks(mz: np.ndarray, it: np.ndarray, prec_mz: float, max_peaks: int = 160, floor: float = 1e-3):
    mz = np.asarray(mz, dtype=np.float64); it = np.asarray(it, dtype=np.float64)
    if len(mz) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    keep = (mz <= prec_mz + 2.0) & (mz > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0 or it.max() <= 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    it = it / it.max()
    keep = it >= floor
    mz, it = mz[keep], it[keep]
    if len(mz) > max_peaks:
        sel = np.argsort(-it)[:max_peaks]
        mz, it = mz[sel], it[sel]
    o = np.argsort(mz)
    return mz[o].astype(np.float32), np.sqrt(it[o]).astype(np.float32)


def _merge_peaks(pairs: List[Tuple[np.ndarray, np.ndarray]], mz_tol: float = 0.005):
    mzs, its = [], []
    for mz, it in pairs:
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
        if len(mz) == 0 or it.max() <= 0:
            continue
        mzs.append(mz); its.append(it / it.max())
    if not mzs:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mz = np.concatenate(mzs); it = np.concatenate(its)
    o = np.argsort(mz); mz, it = mz[o], it[o]
    keep = np.ones(len(mz), bool); last = 0
    for j in range(1, len(mz)):
        if mz[j] - mz[last] < mz_tol:
            if it[j] >= it[last]:
                keep[last] = False; last = j
            else:
                keep[j] = False
        else:
            last = j
    return mz[keep].astype(np.float32), it[keep].astype(np.float32)


def _collate_fpnet(items: Sequence[dict], device: torch.device):
    B = len(items)
    N = max(1, max(len(x["mz"]) for x in items))
    mz = np.zeros((B, N), np.float32); it = np.zeros((B, N), np.float32); pad = np.ones((B, N), bool)
    for i, x in enumerate(items):
        n = len(x["mz"])
        mz[i, :n] = x["mz"]; it[i, :n] = x["it"]; pad[i, :n] = False
        if n == 0:
            pad[i, 0] = False
    T = lambda a, dt: torch.as_tensor(np.asarray(a, dt), device=device)
    return (
        T(mz, np.float32), T(it, np.float32), T(pad, bool),
        T([x["prec"] for x in items], np.float32),
        T([x["adduct_ix"] for x in items], np.int64),
        T([x["ce"] for x in items], np.float32),
        T([x["ce_known"] for x in items], np.float32),
        T([x["n_merged"] / 4.0 for x in items], np.float32),
        T([x["mode"] for x in items], np.float32),
    )


def _find_files(roots: Sequence[str], pat: str) -> List[str]:
    out = []
    for rt in roots:
        for p in glob.glob(str(Path(rt) / "**" / pat), recursive=True):
            if "sample_submission" not in p.replace("\\", "/").split("/"):
                out.append(p)
    return sorted(out, key=len)


def _file_content_sig(pt: Path) -> Tuple[int, str]:
    sz = int(pt.stat().st_size)
    h = hashlib.sha256()
    with open(pt, "rb") as f:
        h.update(f.read(262_144))
        if sz > 327_680:
            f.seek(sz - 65_536)
            h.update(f.read(65_536))
    return (sz, h.hexdigest()[:16])


@torch.no_grad()
def build_v83_union_candidates(
    active_mids: List[str],
    v81_ranked_by_mid: Dict[str, List[Tuple[str, str, str]]],
    row_indices: np.ndarray,
    row_mol_ids: np.ndarray,
    q_mzs: np.ndarray,
    q_ints: np.ndarray,
    q_offsets: np.ndarray,
    q_lengths: np.ndarray,
    q_features: np.ndarray,
    q_adducts: Optional[np.ndarray],
    q_ce_resolved: Optional[np.ndarray],
    neutral_by_mid: Dict[str, float],
    v82_hits_by_mid: Optional[Dict[str, List[dict]]] = None,
    dual_sync_tol_by_mid: Optional[Dict[str, float]] = None,
    cfg_obj: Any = None,
    input_roots: Optional[List[str]] = None,
    device: Optional[torch.device] = None,
    parse_candidate_fn: Optional[Callable] = None,
    q_ce_n: Optional[np.ndarray] = None,
    n1c_anchors_by_mid: Optional[Dict[str, list]] = None,
) -> Tuple[Dict[str, Dict[str, dict]], Dict[str, Any]]:
    """Build Unified Curated-Pool U v81 De Novo U v82 SpectralLib union candidates & score with Multi-FPNet + 4x Public Scorers."""
    t0 = time.time()
    roots = input_roots if input_roots is not None else ["/kaggle/input"]
    dev = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_v87 = bool(getattr(cfg_obj, "use_v87_upgrades", False)) if cfg_obj is not None else False
    use_v88 = bool(getattr(cfg_obj, "use_v88_upgrades", False)) if cfg_obj is not None else False
    use_v89 = bool(getattr(cfg_obj, "use_v89_upgrades", False)) if cfg_obj is not None else False
    top_pool_k = int(getattr(cfg_obj, "v83_top_pool_k", 50 if (use_v87 or use_v88 or use_v89) else 35)) if cfg_obj is not None else 35
    pcl_extra_k = int(getattr(cfg_obj, "v83_pcl_extra_k", 8)) if cfg_obj is not None else 8
    chebi_extra_k = int(getattr(cfg_obj, "v88_chebi_extra_k", 6)) if (use_v88 or use_v89) else 0
    congener_extra_k = int(getattr(cfg_obj, "v89_congener_extra_k", 6)) if use_v89 else 0
    vt0_extra_k = int(getattr(cfg_obj, "v85_vt0_extra_k", 6 if use_v89 else 4)) if (cfg_obj is not None and getattr(cfg_obj, "use_v85_vt0", False)) else 0
    if use_v89 and vt0_extra_k == 4:
        vt0_extra_k = int(getattr(cfg_obj, "v89_vt0_extra_k", 6))
    use_dreams = bool(getattr(cfg_obj, "use_v86_dreamsfp", False)) if cfg_obj is not None else False
    w_dreams = float(getattr(cfg_obj, "v86_w_dreamsfp", 0.60 if use_v88 else (0.50 if use_v87 else 0.40))) if cfg_obj is not None else 0.40
    if use_v88 and abs(w_dreams - 0.40) < 1e-6:
        w_dreams = float(getattr(cfg_obj, "v88_w_dreamsfp", 0.60))
    pc105m_extra_k = int(getattr(cfg_obj, "v86_pc105m_extra_k", 8 if (use_v87 or use_v88) else 6)) if (cfg_obj is not None and getattr(cfg_obj, "use_v86_pubchem105m", False)) else 0
    pc105m_budget_s = float(getattr(cfg_obj, "v88_pc105m_budget_s", 1200.0)) if cfg_obj is not None else 1200.0
    pool_ppm = float(getattr(cfg_obj, "v83_pool_ppm", 15.0)) if cfg_obj is not None else 15.0

    audit: Dict[str, Any] = {
        "n_mols": len(active_mids), "fpnet_ckpts": [], "dreamsfp_loaded": False,
        "pub_scorers": [], "pcl_loaded": False, "chebi_lmsd_loaded": False,
        "vt0_loaded": False, "pc105m_loaded": False, "pc105m_wall_sec": 0.0,
    }

    # 1. Locate `casmi26-v2-pool`
    pm_hits = _find_files(roots, "pool_meta.parquet")
    pfp_hits = _find_files(roots, "pool_fp.npy")
    fb_hits = _find_files(roots, "fp_bits.npy")
    if not (pm_hits and pfp_hits and fb_hits):
        audit["error"] = "casmi26-v2-pool not found"
        return {}, audit
    pm_cols = ["key", "smiles", "mass", "src", "formula", "np_likeness", "pid"]
    try:
        pm = pd.read_parquet(pm_hits[0], columns=pm_cols)
    except Exception:
        try:
            pm = pd.read_parquet(pm_hits[0], columns=["key", "smiles", "mass", "src", "formula", "np_likeness"])
        except Exception:
            pm = pd.read_parquet(pm_hits[0], columns=["key", "smiles", "mass", "src"])
    pfp = np.load(pfp_hits[0], mmap_mode="r")
    fp_bits = np.load(fb_hits[0])
    nbits = int(len(fp_bits))
    pmass = pm["mass"].to_numpy(dtype=np.float64)
    pkeys = pm["key"].astype(str).to_numpy()
    ppids = pm["pid"].to_numpy(dtype=np.int64) if "pid" in pm.columns else np.arange(len(pm), dtype=np.int64)
    psmis = pm["smiles"].astype(str).to_numpy()
    psrc = pm["src"].to_numpy()
    pforms = pm["formula"].astype(str).to_numpy() if "formula" in pm.columns else None
    pnplik = pm["np_likeness"].fillna(0.0).to_numpy(dtype=np.float32) if "np_likeness" in pm.columns else None
    audit["pool_n"] = int(len(pm)); audit["nbits"] = nbits

    # 2. Discover ALL compatible 10,226-bit FPNet checkpoints (incl. OUR 100%-data NP-Ext WiSE-0.85 specialists!)
    _np_triples = (
        ("fpnet_full1_optA_wise85_fp16.pt", "fpnet_full1_np_ext_wise85_fp16.pt", "fpnet_full1.pt"),
        ("fpnet_0_optA_wise85_fp16.pt", "fpnet_0_np_ext_wise85_fp16.pt", "fpnet_0.pt"),
        ("fpnet_1_optA_wise85_fp16.pt", "fpnet_1_np_ext_wise85_fp16.pt", "fpnet_1.pt"),
    )
    cand_fp_pts: List[str] = []
    for _optA_pat, _np_pat, _base_pat in _np_triples:
        _hits = []
        if use_v87 or use_v88 or use_v89:
            _hits = _find_files(roots, _optA_pat) or _find_files(roots, _np_pat)
        cand_fp_pts.extend(_hits if _hits else _find_files(roots, _base_pat))
    cand_fp_pts.extend(_find_files(roots, "fpnet_fold0.pt"))
    # Deduplicate by content signature (size + head/tail sha256) so identical checkpoints across datasets are never double-counted!
    fp_models: List[Tuple[FPNet10k, float, bool]] = []
    seen_fp_sig = set()
    for pt in cand_fp_pts:
        sig = _file_content_sig(Path(pt))
        if sig in seen_fp_sig:
            continue
        try:
            ck = torch.load(pt, map_location="cpu", weights_only=False)
            if isinstance(ck, dict) and int(ck.get("nbits", -1)) == nbits and "model" in ck and "elem_head.0.weight" in ck["model"]:
                m_fp = FPNet10k(nbits, d=int(ck["d"]), layers=int(ck["layers"]), heads=int(ck.get("heads", 8)))
                sd_fp = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()}
                m_fp.load_state_dict(sd_fp)
                _pt_name = Path(pt).name
                w_m = 2.0 if ("optA" in _pt_name or "np_ext" in _pt_name) else 1.0
                _is_infonce = ("fold0" not in _pt_name)
                fp_models.append((m_fp.to(dev).eval(), w_m, _is_infonce))
                seen_fp_sig.add(sig)
                audit["fpnet_ckpts"].append(_pt_name)
        except Exception:
            continue
    if not fp_models:
        audit["error"] = "no compatible 10226-bit FPNet checkpoints found"
        return {}, audit

    # 3. Group query scans by molecule & build FPNet views
    mol_to_rows: Dict[str, List[int]] = defaultdict(list)
    active_set = set(str(m) for m in active_mids)
    for r in row_indices:
        ms = str(row_mol_ids[r])
        if ms in active_set:
            mol_to_rows[ms].append(int(r))

    all_views, slices = [], []
    mol_scan_dicts: Dict[str, List[dict]] = {}
    for mid in active_mids:
        ms = str(mid)
        nm = float(neutral_by_mid.get(ms, 0.0))
        by_am = defaultdict(list)
        views_s, views_m = [], []
        sdicts = []
        for r in mol_to_rows.get(ms, []):
            a = int(q_offsets[r]); b = a + int(q_lengths[r])
            mz = np.asarray(q_mzs[a:b], dtype=np.float64)
            it = np.asarray(q_ints[a:b], dtype=np.float64)
            pol = 1.0 if float(q_features[r, 0]) > 0.5 else -1.0
            prec = float(q_features[r, 1])
            add = str(q_adducts[r]) if (q_adducts is not None and r < len(q_adducts)) else ("[M+H]+" if pol > 0 else "[M-H]-")
            ce_v = float(q_ce_resolved[r]) if (q_ce_resolved is not None and r < len(q_ce_resolved) and np.isfinite(q_ce_resolved[r]) and q_ce_resolved[r] > 0) else float(q_features[r, 2])
            ce_v = ce_v if (np.isfinite(ce_v) and ce_v > 0) else 0.0
            ce_nv = int(q_ce_n[r]) if (use_v87 and q_ce_n is not None and r < len(q_ce_n) and int(q_ce_n[r]) >= 1) else 1
            ad_ix = FPNET_ADDUCT_IX.get(add, FPNET_ADDUCT_IX["<unk>"])
            pm_a, pi_a = _fpnet_prep_peaks(mz, it, prec)
            if len(pm_a) > 0:
                views_s.append(dict(mz=pm_a, it=pi_a, prec=prec, adduct_ix=ad_ix, ce=ce_v, ce_known=1.0 if ce_v > 0 else 0.0, n_merged=min(max(1, ce_nv), 8), mode=pol))
                by_am[(add, pol, ad_ix)].append((mz, it, prec, ce_v, ce_nv))
                sdicts.append(dict(mz=mz, it=it, prec=prec, adduct=add, mode="positive" if pol > 0 else "negative", ce=ce_v))
        for (add, pol, ad_ix), grp in by_am.items():
            if len(grp) >= 2:
                mmz, mit = _merge_peaks([(g[0], g[1]) for g in grp])
                prec_m = float(np.median([g[2] for g in grp]))
                ces = [g[3] for g in grp if g[3] > 0]
                ce_m = float(np.mean(ces)) if ces else 0.0
                pm_a, pi_a = _fpnet_prep_peaks(mmz, mit, prec_m)
                if len(pm_a) > 0:
                    nm_grp = sum(max(1, g[4]) for g in grp) if use_v87 else len(grp)
                    views_m.append(dict(mz=pm_a, it=pi_a, prec=prec_m, adduct_ix=ad_ix, ce=ce_m, ce_known=1.0 if ces else 0.0, n_merged=min(nm_grp, 8), mode=pol))
        s0 = len(all_views); all_views.extend(views_s); s1 = len(all_views)
        all_views.extend(views_m); m1 = len(all_views)
        slices.append((s0, s1, s1, m1))
        mol_scan_dicts[ms] = sdicts

    # 4. Run Multi-FPNet Bank across all views (+ optional Scale-Matched `DreamsFP-D2` Dual-Architecture Backbone!)
    Z_views = np.zeros((len(all_views), nbits), dtype=np.float32)
    use_amp = (dev.type == "cuda")
    amp_dt = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(dev)[0] >= 8) else torch.float16
    for s in range(0, len(all_views), 64):
        args = _collate_fpnet(all_views[s:s + 64], dev)
        ctx = torch.amp.autocast("cuda", dtype=amp_dt) if use_amp else contextlib.nullcontext()
        with ctx:
            zs_b, ws_b = [], []
            for m, w_m, _is_infonce in fp_models:
                zm = m(*args)[0].float()
                sd_m = zm.std(dim=-1, keepdim=True) + 1e-6
                # Smoothly normalize ALL InfoNCE/WiSE FPNet checkpoints (`full1, 0, 1` — base or `np_ext`,
                # eliminating any discontinuous `sd > 5.0` cliff when WiSE-0.85 shrinks raw logit std to ~4.5!)
                # to common std=10.0 while keeping pure-BCE `fpnet_fold0` (~1.7) at its natural gentle diversity vote!
                if _is_infonce:
                    zm = zm * (10.0 / sd_m)
                else:
                    zm = torch.where(sd_m > 5.0, zm * (10.0 / sd_m), zm)
                zs_b.append(zm * w_m); ws_b.append(w_m)
            z_acc = torch.stack(zs_b).sum(0) / float(sum(ws_b))
        Z_views[s:s + 64] = z_acc.cpu().numpy()
    del fp_models
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Standardize InfoNCE-scale multi-FPNet ensemble logits (`fp_std ~ 7.2`) to `std = 10.0` so Dual-Geometry
    # Bernoulli log-likelihood clipping `±13.8155` operates at exact calibrated InfoNCE scale (+0.0031 InP / +0.0040 non-NP on UNSEEN_159!).
    if len(all_views) > 0:
        _fp_sd0 = np.std(Z_views, axis=1, keepdims=True) + 1e-6
        if float(np.median(_fp_sd0)) > 3.0:
            Z_views = Z_views * (10.0 / _fp_sd0)

    if use_dreams and len(all_views) > 0:
        dm_pts = _find_files(roots, "dreamsfp_d2.pt")
        if dm_pts:
            try:
                from .dreams_model import load_dreams_fp as _load_dm_fp, fp_to_dreams_spec as _fp_to_dm_spec
                dm_net = _load_dm_fp(dm_pts[0], device=dev)
                if int(dm_net.nbits) == nbits:
                    # Auto-apply OUR Natural-Product + Clean-External WiSE-FT delta (`0.0s` extra inference time;
                    # strictly zero-leakage +0.0366 CASMI / +0.0408 MRR / +6.7% Hit@1 on 150 unseen timsTOF NPs!).
                    for _delta_fn in ("dreamsfp_d2_optA_wise80_delta.pt", "dreamsfp_d2_np_ext_full_wise80_delta.pt", "dreamsfp_d2_np_ext_wise80_delta.pt"):
                        _d_pts = _find_files(roots, _delta_fn)
                        if _d_pts:
                            _ck_d = torch.load(_d_pts[0], map_location="cpu", weights_only=False)
                            if isinstance(_ck_d, dict) and _ck_d.get("arch") == "dreams_fp_delta" and int(_ck_d.get("nbits", -1)) == nbits:
                                _sd_d = {k: (v.float().to(dev) if v.is_floating_point() else v.to(dev)) for k, v in _ck_d["delta"].items()}
                                dm_net.load_state_dict(_sd_d, strict=False)
                                audit["dreamsfp_np_delta"] = Path(_d_pts[0]).name
                                audit["dreamsfp_np_alpha"] = float(_ck_d.get("alpha", 1.0))
                                del _ck_d, _sd_d
                            break
                    Z_dm = np.zeros((len(all_views), nbits), dtype=np.float32)
                    for s in range(0, len(all_views), 32):
                        mz_c, it_c, pad_c, prec_c, ad_c, ce_c, cek_c, mer_c, mod_c = _collate_fpnet(all_views[s:s + 32], torch.device("cpu"))
                        spec_t = _fp_to_dm_spec(mz_c, it_c, pad_c, prec_c, mod_c, dm_net.n_peaks, dm_net.fcfg.neg_shift).to(dev)
                        ctx = torch.amp.autocast("cuda", dtype=amp_dt) if use_amp else contextlib.nullcontext()
                        with ctx:
                            z_d = dm_net.forward_spec(spec_t, ad_c.to(dev), ce_c.to(dev), cek_c.to(dev), mer_c.to(dev), mod_c.to(dev))[0].float()
                        Z_dm[s:s + 32] = z_d.cpu().numpy()
                    # RMS-scale-match DreamsFP logits to FPNet10k logits (`10.0` when multi-FPNet InfoNCE is loaded) so neither architecture drowns the other!
                    fp_std = np.std(Z_views, axis=1, keepdims=True) + 1e-6
                    dm_std = np.std(Z_dm, axis=1, keepdims=True) + 1e-6
                    Z_dm_scaled = Z_dm * (fp_std / dm_std)
                    Z_views = (1.0 - w_dreams) * Z_views + w_dreams * Z_dm_scaled
                    audit["dreamsfp_loaded"] = True
                    audit["dreamsfp_ckpt"] = Path(dm_pts[0]).name
                del dm_net
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception as _dme:
                audit["dreamsfp_error"] = repr(_dme)

    # Optional Zero-RAM `105.9M` PubChem Tier (`FingerprintIndex` + `CandidateView` inside `casmi26-pubchem-popularity-prior`!)
    pc_idx = pc_cv = pc_off_mm = pc_smi_mm = pc_lsyn_mm = None
    pc_sup_mm: Dict[int, Tuple[Any, Any]] = {}
    if pc105m_extra_k > 0:
        fi_hits = _find_files(roots, "fingerprint_index.py")
        for fi_p in fi_hits:
            pop_root = Path(fi_p).parent
            if (pop_root / "INDEX.json").exists() and (pop_root / "casmi26-pubchem-tier" / "pc_mass.npy").exists():
                try:
                    import importlib.util as _ilu
                    _sp = _ilu.spec_from_file_location("_v86_fp_index", str(fi_p))
                    _mod = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_mod)
                    pc_idx = _mod.FingerprintIndex(pop_root, collection="pubchem", cache_parts=2)
                    pc_cv = _mod.CandidateView(pop_root)
                    pc_off_mm = np.load(pop_root / "casmi26-pubchem-tier" / "pc_off.npy", mmap_mode="r", allow_pickle=False)
                    pc_smi_mm = np.load(pop_root / "casmi26-pubchem-tier" / "pc_smiles.npy", mmap_mode="r", allow_pickle=False)
                    if (pop_root / "pc_lsynonyms.npy").exists():
                        pc_lsyn_mm = np.load(pop_root / "pc_lsynonyms.npy", mmap_mode="r", allow_pickle=False)
                        audit["pc105m_lsyn_loaded"] = True
                    for _org_i, _pref in ((1, "delta_pc_"), (2, "growth_pc_")):
                        _op, _sp_f = pop_root / f"{_pref}off.npy", pop_root / f"{_pref}smiles.npy"
                        if _op.exists() and _sp_f.exists():
                            pc_sup_mm[_org_i] = (
                                np.load(_op, mmap_mode="r", allow_pickle=False),
                                np.load(_sp_f, mmap_mode="r", allow_pickle=False),
                            )
                    audit["pc105m_loaded"] = True
                    audit["pc105m_n"] = int(pc_idx.spec["rows"])
                    audit["pc105m_sup_origins"] = sorted(pc_sup_mm.keys())
                    break
                except Exception as _pce:
                    audit["pc105m_error"] = repr(_pce)
                    pc_idx = pc_cv = pc_lsyn_mm = None
                    pc_sup_mm = {}

    # Optional PubChemLite-2026 (1.205M fresh COCONUT-2026 + PubChemLite-2026)
    pcl_hits = _find_files(roots, "external_candidates.parquet")
    pcl_mass = pcl_smis = pcl_coco = None
    if pcl_hits and pcl_extra_k > 0:
        try:
            pcl_df = pd.read_parquet(pcl_hits[0], columns=["smiles", "exact_mass", "in_coconut"])
            pcl_mass = pcl_df["exact_mass"].to_numpy(dtype=np.float64)
            pcl_smis = pcl_df["smiles"].astype(str).to_numpy()
            pcl_coco = pcl_df["in_coconut"].fillna(False).to_numpy(dtype=bool)
            audit["pcl_loaded"] = True; audit["pcl_n"] = int(len(pcl_df))
        except Exception:
            pcl_mass = None

    # Optional Zero-RAM mmap `47.7M` Virtual Natural Products (`ishankarnick/casmi26-vt0` + `casmi26-vtlp` + `casmi26-vtpid`)!
    vt_mass = vt_off = vt_smis = vt_npar = vt_pc = vt_lp = vt_pid = None
    _vt_key_to_pid: Dict[str, int] = {}
    if vt0_extra_k > 0:
        vt_hits = _find_files(roots, "vt_mass.npy")
        if vt_hits:
            try:
                vdir = Path(vt_hits[0]).parent
                if (vdir / "vt_off.npy").exists() and (vdir / "vt_smiles.npy").exists():
                    vt_mass = np.load(vdir / "vt_mass.npy", mmap_mode="r")
                    vt_off = np.load(vdir / "vt_off.npy", mmap_mode="r")
                    vt_smis = np.load(vdir / "vt_smiles.npy", mmap_mode="r")
                    vt_npar = np.load(vdir / "vt_npar.npy", mmap_mode="r") if (vdir / "vt_npar.npy").exists() else None
                    vt_pc = np.load(vdir / "vt_pc.npy", mmap_mode="r") if (vdir / "vt_pc.npy").exists() else None
                    audit["vt0_loaded"] = True; audit["vt0_n"] = int(len(vt_mass))
                    if use_v89:
                        _lp_hits = _find_files(roots, "vt_lp_mit.npy") or _find_files(roots, "vt_lp_e1.npy")
                        if _lp_hits:
                            _cand_lp = np.load(_lp_hits[0], mmap_mode="r")
                            if len(_cand_lp) == len(vt_mass):
                                vt_lp = _cand_lp
                                audit["vt_lp_loaded"] = True
                                audit["vt_lp_src"] = Path(_lp_hits[0]).name
                        _pid_hits = _find_files(roots, "vt_pid.npy")
                        if _pid_hits:
                            _cand_pid = np.load(_pid_hits[0], mmap_mode="r")
                            if len(_cand_pid) == len(vt_mass):
                                vt_pid = _cand_pid
                                audit["vt_pid_loaded"] = True
                                if n1c_anchors_by_mid:
                                    _want_k = {str(a[1]) for _al in n1c_anchors_by_mid.values() for a in _al if len(a) >= 2}
                                    if _want_k:
                                        for _pk, _pp in zip(pkeys, ppids):
                                            if _pk in _want_k:
                                                _vt_key_to_pid[_pk] = int(_pp)
                                        audit["vt_pid_matched_anchors"] = int(len(_vt_key_to_pid))
            except Exception:
                vt_mass = None

    # Optional ChEBI + LIPID MAPS LMSD biological candidate bank (`sergiomalv/casmi-chebi-lmsd-structures`, CC BY 4.0)
    chebi_bank = None
    if chebi_extra_k > 0:
        try:
            from route2.v88_trimodal_bio import load_v88_chebi_lmsd_bank, query_v88_chebi_lmsd_candidates
            chebi_bank = load_v88_chebi_lmsd_bank(roots, exclude_keys=set(pkeys.tolist()))
            if chebi_bank is not None:
                audit["chebi_lmsd_loaded"] = True
                audit["chebi_lmsd_new_n"] = int(len(chebi_bank["keys"]))
        except Exception:
            chebi_bank = None

    # 5. Retrieve Top-K curated pool + PubChemLite-2026 + ChEBI/LMSD + 105.9M PubChem + 47.7M vt0 U v81 U v82!
    # CRITICAL I/O OPTIMIZATION: Iterate in strictly ascending neutral-mass order so 43 GB sharded `pc105m`
    # (`cache_parts=2`), `vt0`, `PubChemLite`, and `pool_fp` are scanned sequentially (~20x faster disk I/O)!
    unions: Dict[str, Dict[str, dict]] = {}
    pc105m_elapsed_s = 0.0
    pc105m_skipped_t1 = 0
    pc105m_budget_stops = 0
    congener_mols = 0
    congener_added = 0
    vt0_ps_mols = 0
    vt0_ps_added = 0
    _gen_congeners_fn = None
    if congener_extra_k > 0 and n1c_anchors_by_mid:
        try:
            from route2.v89_congener import generate_n1c_congeners_for_mol as _gen_congeners_fn
        except Exception:
            _gen_congeners_fn = None
    mol_order = sorted(range(len(active_mids)), key=lambda i: float(neutral_by_mid.get(str(active_mids[i]), 0.0)))
    for idx_m in mol_order:
        mid = active_mids[idx_m]
        ms = str(mid)
        s0, s1, m0, m1 = slices[idx_m]
        nm = float(neutral_by_mid.get(ms, 0.0))
        if m1 <= s0 or nm <= 10.0:
            unions[ms] = {}
            continue
        if use_v87 and (s1 > s0) and (m1 > m0):
            zm = 0.50 * Z_views[s0:s1].mean(axis=0) + 0.50 * Z_views[m0:m1].mean(axis=0)
        else:
            zm = Z_views[s0:m1].mean(axis=0)
        # Exact Bernoulli log-likelihood log-odds (pz = clip(sigmoid(zm), 1e-6, 1-1e-6) -> log(pz/(1-pz)) = clip(zm, +-13.8155))
        zm_ll = np.clip(zm, -13.8155, 13.8155).astype(np.float32)
        eff_ppm = float(dual_sync_tol_by_mid.get(ms, pool_ppm)) if dual_sync_tol_by_mid is not None else pool_ppm
        tol = nm * (eff_ppm * 1e-6)
        lo = int(np.searchsorted(pmass, nm - tol, "left"))
        hi = int(np.searchsorted(pmass, nm + tol, "right"))
        # Widen fallback if strict dual-sync window is empty
        if hi <= lo and eff_ppm < pool_ppm:
            tol = nm * (pool_ppm * 1e-6)
            lo = int(np.searchsorted(pmass, nm - tol, "left"))
            hi = int(np.searchsorted(pmass, nm + tol, "right"))

        union_m: Dict[str, dict] = {}
        if hi > lo:
            packed = np.array(pfp[lo:hi], copy=True)
            bits_mat = np.unpackbits(packed, axis=1)[:, :nbits].astype(np.float32)
            sc_pool = bits_mat @ zm
            sc_pool_ll = bits_mat @ zm_ll
            order = np.argsort(-sc_pool)
            for oi in order:
                if len(union_m) >= top_pool_k:
                    break
                gi = lo + int(oi)
                k = str(pkeys[gi])
                if k in union_m:
                    continue
                smi = str(psmis[gi])
                form_s, _, _, c_smi = get_formula_mw_k14(smi, tautomer_k14=False)
                if not c_smi:
                    continue
                if pforms is not None and pforms[gi]:
                    form_s = str(pforms[gi])
                union_m[k] = dict(
                    ik=k, smi=c_smi, fp_sc=float(sc_pool[oi]), fp_ll=float(sc_pool_ll[oi]), mass=float(pmass[gi]),
                    ppm=1e6 * (float(pmass[gi]) - nm) / nm, formula=form_s,
                    in_pool=True, pool_src=int(psrc[gi]), in_v81=False, v81_rank=999,
                    in_pcl=False, np_likeness=float(pnplik[gi]) if pnplik is not None else 0.0,
                )

        # Optional PubChemLite-2026 supplement (prioritize COCONUT rows & closest exact masses when window > 250!)
        if pcl_mass is not None and pcl_extra_k > 0:
            p_lo = int(np.searchsorted(pcl_mass, nm - tol, "left"))
            p_hi = int(np.searchsorted(pcl_mass, nm + tol, "right"))
            if p_hi > p_lo:
                cand_gis = np.arange(p_lo, p_hi, dtype=np.int64)
                if len(cand_gis) > 250:
                    coco_flag = pcl_coco[cand_gis]
                    dm_abs = np.abs(pcl_mass[cand_gis] - nm)
                    ord_p = np.lexsort((dm_abs, ~coco_flag))[:250]
                    cand_gis = cand_gis[ord_p]
                extras = []
                for gi in cand_gis:
                    smi = str(pcl_smis[gi])
                    form_s, mw, k14_raw, c_smi = get_formula_mw_k14(smi, tautomer_k14=False)
                    if (not c_smi) or (not k14_raw) or (k14_raw in union_m) or (mw is None):
                        continue
                    fvec = compute_fpnet_bits(c_smi, fp_bits)
                    if fvec is None:
                        continue
                    extras.append((float(fvec @ zm), float(fvec @ zm_ll), k14_raw, c_smi, mw, form_s, bool(pcl_coco[gi])))
                extras.sort(key=lambda x: x[0], reverse=True)
                n_added_pcl = 0
                for fp_s, fp_ll_s, _, c_smi, mw, form_s, is_coco in extras[:(pcl_extra_k + 4)]:
                    if n_added_pcl >= pcl_extra_k:
                        break
                    _, _, k14, _ = get_formula_mw_k14(c_smi, parse_candidate_fn=parse_candidate_fn, tautomer_k14=True)
                    if k14 and k14 not in union_m:
                        union_m[k14] = dict(
                            ik=k14, smi=c_smi, fp_sc=fp_s, fp_ll=fp_ll_s, mass=mw, ppm=1e6 * (mw - nm) / nm,
                            formula=form_s, in_pool=True, pool_src=(2 if is_coco else 4),
                            in_v81=False, v81_rank=999, in_pcl=True, np_likeness=0.0,
                        )
                        n_added_pcl += 1

        # Optional ChEBI + LIPID MAPS LMSD biological/lipid candidate expansion (~10-30 hits/mol, < 1s total!)
        if chebi_bank is not None and chebi_extra_k > 0:
            try:
                bio_hits = query_v88_chebi_lmsd_candidates(chebi_bank, nm, ppm_tol=eff_ppm, existing_keys=set(union_m.keys()), max_raw=60)
                bio_scored = []
                for bk, bsmi, bmw, bsrc in bio_hits:
                    form_s, mw, _, c_smi = get_formula_mw_k14(bsmi, tautomer_k14=False)
                    if (not c_smi) or (mw is None):
                        continue
                    fvec = compute_fpnet_bits(c_smi, fp_bits)
                    if fvec is None:
                        continue
                    bio_scored.append((float(fvec @ zm), float(fvec @ zm_ll), c_smi, mw, form_s, bsrc))
                bio_scored.sort(key=lambda x: x[0], reverse=True)
                n_added_bio = 0
                for fp_s, fp_ll_s, c_smi, mw, form_s, bsrc in bio_scored[:(chebi_extra_k + 4)]:
                    if n_added_bio >= chebi_extra_k:
                        break
                    _, _, k14, _ = get_formula_mw_k14(c_smi, parse_candidate_fn=parse_candidate_fn, tautomer_k14=True)
                    if k14 and k14 not in union_m:
                        union_m[k14] = dict(
                            ik=k14, smi=c_smi, fp_sc=fp_s, fp_ll=fp_ll_s, mass=mw, ppm=1e6 * (mw - nm) / nm,
                            formula=form_s, in_pool=True, pool_src=4, in_v81=False, v81_rank=999,
                            in_pcl=False, in_chebi_lmsd=True, bio_src=bsrc, np_likeness=0.0,
                        )
                        n_added_bio += 1
            except Exception:
                pass

        # Optional Zero-RAM `105.9M` PubChem Tier (`FingerprintIndex @ zm + DocPrior + LOTUS`) — competes cleanly in 3-Way Physics Meta-Gate!
        _best_lib_m = max((float(h.get("ent", 0.0)) for h in (v82_hits_by_mid or {}).get(ms, [])), default=0.0)
        if pc_idx is not None and pc_cv is not None and pc105m_extra_k > 0:
            if _best_lib_m >= 0.80:
                pc105m_skipped_t1 += 1
            elif pc105m_elapsed_s >= pc105m_budget_s:
                pc105m_budget_stops += 1
            else:
                _t_pc0 = time.time()
                try:
                    win = pc_cv.window(nm, ppm=eff_ppm, fields=("lsid", "lpmid", "lotus_refs", "np"), smiles=False)
                    is_base = (win["origin"] == 0)
                    if np.any(is_base):
                        b_rows = win["source_row"][is_base]
                        b_mass = win["mass"][is_base].astype(np.float64)
                        b_lsid = np.ma.filled(win["lsid"][is_base], 0.0).astype(np.float32)
                        b_lpmid = np.ma.filled(win["lpmid"][is_base], 0.0).astype(np.float32)
                        b_lotus = np.ma.filled(win["lotus_refs"][is_base], 0).astype(np.int32)
                        b_np = np.ma.filled(win["np"][is_base], 0).astype(np.uint8)
                        b_pop = b_lsid + b_lpmid
                        if len(b_rows) > 3000:
                            # Keep all NP/LOTUS rows + highest-documented rows up to 3,000 for <15 ms/mol speed!
                            pri = b_pop + 0.8 * np.log1p(b_lotus.astype(np.float32)) + 2.0 * (b_np > 0).astype(np.float32) - 0.05 * np.abs(1e6 * (b_mass - nm) / nm)
                            sel_i = np.argpartition(-pri, 2999)[:3000]
                            b_rows, b_mass, b_pop, b_lotus, b_np = b_rows[sel_i], b_mass[sel_i], b_pop[sel_i], b_lotus[sel_i], b_np[sel_i]
                        fp_pk, _, st_pc = pc_idx.get(b_rows, view="public")
                        valid_pc = (st_pc == 0)
                        if np.any(valid_pc):
                            b_rows, b_mass, b_pop, b_lotus, b_np = b_rows[valid_pc], b_mass[valid_pc], b_pop[valid_pc], b_lotus[valid_pc], b_np[valid_pc]
                            bits_pc = np.unpackbits(fp_pk[valid_pc], axis=1)[:, :nbits].astype(np.float32)
                            sc_fp_pc = bits_pc @ zm
                            sc_ll_pc = bits_pc @ zm_ll
                            # v7 Pre-Selection (proven 93.9% -> 98.4% recall on 246 out-of-pool np_panel NPs, 100% zero-LOTUS!):
                            # Pre-filter to Top-1024 by FPNet to veto spectral-garbage high-pop drugs, then take Union of
                            # pure FPNet winners (protecting novel/zero-pop hits) + prior-assisted winners (0.25*pop + 0.25*log1p(lotus))!
                            if len(sc_fp_pc) > 1024:
                                tm = np.argpartition(-sc_fp_pc, 1023)[:1024]
                                b_rows, b_mass, b_pop, b_lotus, b_np = b_rows[tm], b_mass[tm], b_pop[tm], b_lotus[tm], b_np[tm]
                                sc_fp_pc, sc_ll_pc = sc_fp_pc[tm], sc_ll_pc[tm]
                            mu_pc = float(sc_fp_pc.mean()) if len(sc_fp_pc) >= 2 else 0.0
                            sd_pc = float(sc_fp_pc.std()) + 1e-6 if len(sc_fp_pc) >= 2 else 1.0
                            pc_z_arr = (sc_fp_pc - mu_pc) / sd_pc
                            b_lsyn = np.asarray(pc_lsyn_mm[b_rows], dtype=np.float32) if (pc_lsyn_mm is not None and len(b_rows) > 0 and int(b_rows.max()) < len(pc_lsyn_mm)) else np.zeros(len(b_rows), dtype=np.float32)
                            b_lsyn = np.where(np.isfinite(b_lsyn), np.clip(b_lsyn, 0.0, 12.0), 0.0)
                            # Exact CLAW/v19 calibrated S_pc = z_pc + 0.25*pop + 0.20*log1p(lotus) (proven 0.0% InPool FP & 60.6% OutOfPool TP @ 100.0% prec on np_panel!)
                            pc_S_arr = pc_z_arr + 0.25 * np.minimum(b_pop, 18.0) + 0.20 * np.log1p(b_lotus.astype(np.float32))
                            sc_comb_pc = pc_S_arr + (0.30 * b_lsyn if use_v87 else 0.05 * np.log1p(b_lotus.astype(np.float32)))
                            pure_k = max(2, int(pc105m_extra_k * 0.4))
                            ord_pure = list(np.argsort(-sc_fp_pc)[:(pure_k * 3 + 4)])
                            ord_pri = list(np.argsort(-sc_comb_pc)[:(pc105m_extra_k * 3 + 8)])
                            def _admit_pc_list(ord_list, cap_n, already_n):
                                added = 0
                                for oi in ord_list:
                                    if (already_n + added) >= pc105m_extra_k or added >= cap_n:
                                        break
                                    ri = int(b_rows[oi])
                                    s0_b = int(pc_off_mm[ri]); s1_b = int(pc_off_mm[ri + 1])
                                    raw_s = pc_smi_mm[s0_b:s1_b].tobytes().decode("ascii", errors="ignore").strip()
                                    form_s, mw, _, c_smi = get_formula_mw_k14(raw_s, tautomer_k14=False)
                                    if (not c_smi) or (mw is None):
                                        continue
                                    _, _, k14, _ = get_formula_mw_k14(c_smi, parse_candidate_fn=parse_candidate_fn, tautomer_k14=True)
                                    if k14 and k14 not in union_m:
                                        union_m[k14] = dict(
                                            ik=k14, smi=c_smi, fp_sc=float(sc_fp_pc[oi]), fp_ll=float(sc_ll_pc[oi]), mass=mw, ppm=1e6 * (mw - nm) / nm,
                                            formula=form_s, in_pool=False, pool_src=0, in_v81=False, v81_rank=999,
                                            in_pcl=False, in_vt0=False, in_pc105m=True,
                                            pc_pop=float(b_pop[oi]), pc_lotus_refs=int(b_lotus[oi]), pc_is_np=int(b_np[oi] > 0),
                                            pc_S=float(pc_S_arr[oi]), pc_z=float(pc_z_arr[oi]), pc_lsyn=float(b_lsyn[oi]),
                                            np_likeness=0.0,
                                        )
                                        added += 1
                                return already_n + added
                            n_added_pc = _admit_pc_list(ord_pure, pure_k, 0)
                            _admit_pc_list(ord_pri, pc105m_extra_k - n_added_pc, n_added_pc)
                    # Also sweep fresh 2026 `delta` (origin=1) & `growth` (origin=2) PubChem/LOTUS additions (~47k total, <0.5 ms/mol!)
                    is_sup = (win["origin"] > 0)
                    if pc_sup_mm and np.any(is_sup):
                        s_orgs = win["origin"][is_sup]
                        s_rows = win["source_row"][is_sup]
                        s_pop = np.ma.filled(win["lsid"][is_sup], 0.0).astype(np.float32) + np.ma.filled(win["lpmid"][is_sup], 0.0).astype(np.float32)
                        s_lotus = np.ma.filled(win["lotus_refs"][is_sup], 0).astype(np.int32)
                        s_np = np.ma.filled(win["np"][is_sup], 0).astype(np.uint8)
                        sup_cands = []
                        for si in range(min(len(s_rows), 25)):
                            mm_pair = pc_sup_mm.get(int(s_orgs[si]))
                            if mm_pair is None:
                                continue
                            off_s, smi_s = mm_pair
                            ri = int(s_rows[si])
                            raw_s = smi_s[int(off_s[ri]):int(off_s[ri + 1])].tobytes().decode("ascii", errors="ignore").strip()
                            form_s, mw, k14_raw, c_smi = get_formula_mw_k14(raw_s, tautomer_k14=False)
                            if (not c_smi) or (not k14_raw) or (k14_raw in union_m) or (mw is None):
                                continue
                            fvec = compute_fpnet_bits(c_smi, fp_bits)
                            if fvec is None:
                                continue
                            sup_cands.append((float(fvec @ zm), float(fvec @ zm_ll), c_smi, mw, form_s, float(s_pop[si]), int(s_lotus[si]), int(s_np[si] > 0)))
                        sup_cands.sort(key=lambda x: x[0], reverse=True)
                        n_sup_added = 0
                        for fp_s, fp_ll_s, c_smi, mw, form_s, pop_v, lot_v, np_v in sup_cands[:4]:
                            if n_sup_added >= 2:
                                break
                            _, _, k14, _ = get_formula_mw_k14(c_smi, parse_candidate_fn=parse_candidate_fn, tautomer_k14=True)
                            if k14 and k14 not in union_m:
                                union_m[k14] = dict(
                                    ik=k14, smi=c_smi, fp_sc=fp_s, fp_ll=fp_ll_s, mass=mw, ppm=1e6 * (mw - nm) / nm,
                                    formula=form_s, in_pool=False, pool_src=0, in_v81=False, v81_rank=999,
                                    in_pcl=False, in_vt0=False, in_pc105m=True,
                                    pc_pop=pop_v, pc_lotus_refs=lot_v, pc_is_np=np_v,
                                    np_likeness=0.0,
                                )
                                n_sup_added += 1
                except Exception:
                    pass
                finally:
                    pc105m_elapsed_s += time.time() - _t_pc0

        # Optional Zero-RAM mmap `47.7M` Virtual NPs (`vt0` + `casmi26-vtlp` learned prior + 4-source `casmi26-vtpid` parent-spectrum evidence!)
        if vt_mass is not None and vt0_extra_k > 0:
            v_lo = int(np.searchsorted(vt_mass, nm - tol, "left"))
            v_hi = int(np.searchsorted(vt_mass, nm + tol, "right"))
            if v_hi > v_lo:
                v_gis = np.arange(v_lo, v_hi, dtype=np.int64)
                _anc_by_pid: Dict[int, float] = {}
                if use_v89 and vt_pid is not None and _vt_key_to_pid and n1c_anchors_by_mid:
                    for _a_tup in n1c_anchors_by_mid.get(ms, []):
                        if len(_a_tup) >= 2:
                            _pp = _vt_key_to_pid.get(str(_a_tup[1]))
                            if _pp is not None and float(_a_tup[0]) > _anc_by_pid.get(_pp, 0.0):
                                _anc_by_pid[_pp] = float(_a_tup[0])
                lp_win = np.nan_to_num(np.asarray(vt_lp[v_lo:v_hi], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) if (use_v89 and vt_lp is not None) else None
                ps_win = None
                if _anc_by_pid and vt_pid is not None:
                    _pids_w = np.asarray(vt_pid[v_lo:v_hi], dtype=np.int64)
                    ps_win = np.fromiter((_anc_by_pid.get(int(p), 0.0) for p in _pids_w), dtype=np.float32, count=len(_pids_w))
                _vt_cap = 180 if (use_v89 and (lp_win is not None or ps_win is not None)) else 120
                if len(v_gis) > _vt_cap:
                    np_arr = np.asarray(vt_npar[v_lo:v_hi], dtype=np.int32) if vt_npar is not None else np.zeros(len(v_gis), dtype=np.int32)
                    pc_arr = np.asarray(vt_pc[v_lo:v_hi], dtype=np.int32) if vt_pc is not None else np.zeros(len(v_gis), dtype=np.int32)
                    dm_v = np.abs(np.asarray(vt_mass[v_lo:v_hi], dtype=np.float64) - nm)
                    if use_v89 and (lp_win is not None or ps_win is not None):
                        _pre_sc = 0.35 * np.log1p(np.maximum(np_arr, 0)) + 0.50 * pc_arr - 20.0 * dm_v
                        if lp_win is not None:
                            _pre_sc = _pre_sc + 0.25 * lp_win
                        if ps_win is not None:
                            _pre_sc = _pre_sc + 3.0 * ps_win
                        ord_v = np.argsort(-_pre_sc, kind="stable")[:_vt_cap]
                    else:
                        ord_v = np.lexsort((dm_v, -np_arr, -pc_arr))[:_vt_cap]
                    v_gis = v_gis[ord_v]
                    if lp_win is not None:
                        lp_win = lp_win[ord_v]
                    if ps_win is not None:
                        ps_win = ps_win[ord_v]
                v_ext = []
                for _vi, gi in enumerate(v_gis):
                    s0_b = int(vt_off[gi]); s1_b = int(vt_off[gi + 1])
                    raw_s = bytes(vt_smis[s0_b:s1_b]).decode("ascii", errors="ignore").strip()
                    form_s, mw, k14_raw, c_smi = get_formula_mw_k14(raw_s, tautomer_k14=False)
                    if (not c_smi) or (not k14_raw) or (k14_raw in union_m) or (mw is None):
                        continue
                    fvec = compute_fpnet_bits(c_smi, fp_bits)
                    if fvec is None:
                        continue
                    _lp_v = float(lp_win[_vi]) if lp_win is not None else 0.0
                    _ps_v = float(ps_win[_vi]) if ps_win is not None else 0.0
                    v_ext.append((float(fvec @ zm), float(fvec @ zm_ll), _lp_v, _ps_v, c_smi, mw, form_s))
                if v_ext:
                    if use_v89 and (lp_win is not None or ps_win is not None):
                        # Order strictly WITHIN the vt0 tier using `fp_z + 0.25*vt_lp + 1.0*parent_n1c_modcos`
                        # (`gate=False` discipline: NEVER bias `fp_sc` against pool candidates!)
                        _fps_v = np.array([x[0] for x in v_ext], dtype=np.float64)
                        _mu_v = float(_fps_v.mean())
                        _sd_v = max(float(_fps_v.std(ddof=0)), 1e-6) if len(_fps_v) > 1 else 1.0
                        v_ext.sort(key=lambda x: ((x[0] - _mu_v) / _sd_v) + 0.25 * x[2] + 1.0 * x[3], reverse=True)
                    else:
                        v_ext.sort(key=lambda x: x[0], reverse=True)
                n_added_vt = 0
                _ps_hit_m = 0
                for fp_s, fp_ll_s, _lp_v, _ps_v, c_smi, mw, form_s in v_ext[:(vt0_extra_k + 3)]:
                    if n_added_vt >= vt0_extra_k:
                        break
                    _, _, k14, _ = get_formula_mw_k14(c_smi, parse_candidate_fn=parse_candidate_fn, tautomer_k14=True)
                    if k14 and k14 not in union_m:
                        union_m[k14] = dict(
                            ik=k14, smi=c_smi, fp_sc=fp_s, fp_ll=fp_ll_s, mass=mw, ppm=1e6 * (mw - nm) / nm,
                            formula=form_s, in_pool=False, pool_src=0, in_v81=False, v81_rank=999,
                            in_pcl=False, in_vt0=True, vt_ps=_ps_v, vt_lp=_lp_v, np_likeness=0.0,
                        )
                        n_added_vt += 1
                        if _ps_v > 0.0:
                            _ps_hit_m += 1
                if _ps_hit_m > 0:
                    vt0_ps_mols += 1
                    vt0_ps_added += _ps_hit_m

        # Optional v89 Exact-Delta 46-SMARTS `N-1c`-Anchored Biosynthetic CONGENER Engine (`0.21s`, +0.0078 DM / 0.0000 InP hurt!)
        if _gen_congeners_fn is not None and congener_extra_k > 0 and n1c_anchors_by_mid:
            _m_ancs = n1c_anchors_by_mid.get(ms)
            if _m_ancs:
                try:
                    _c_raw = _gen_congeners_fn(_m_ancs, nm, ppm_tol=20.0, max_anchors=10, max_total_cands=16)
                    _c_sc = []
                    for _cc in _c_raw:
                        form_s, mw, _, c_smi = get_formula_mw_k14(_cc["smi"], tautomer_k14=False)
                        if (not c_smi) or (mw is None):
                            continue
                        fvec = compute_fpnet_bits(c_smi, fp_bits)
                        if fvec is None:
                            continue
                        _c_sc.append((float(fvec @ zm), float(fvec @ zm_ll), c_smi, mw, form_s, _cc["rxn"]))
                    _c_sc.sort(key=lambda x: x[0], reverse=True)
                    _n_c_add = 0
                    for fp_s, fp_ll_s, c_smi, mw, form_s, _rxn in _c_sc[:(congener_extra_k + 4)]:
                        if _n_c_add >= congener_extra_k:
                            break
                        _, _, k14, _ = get_formula_mw_k14(c_smi, parse_candidate_fn=parse_candidate_fn, tautomer_k14=True)
                        if not k14:
                            continue
                        if k14 not in union_m:
                            union_m[k14] = dict(
                                ik=k14, smi=c_smi, fp_sc=fp_s, fp_ll=fp_ll_s, mass=mw, ppm=1e6 * (mw - nm) / nm,
                                formula=form_s, in_pool=False, pool_src=0, in_v81=False, v81_rank=999,
                                in_pcl=False, in_vt0=True, in_congener=True, congener_rxn=_rxn, np_likeness=0.0,
                            )
                            _n_c_add += 1
                    if _n_c_add > 0:
                        congener_mols += 1
                        congener_added += _n_c_add
                except Exception:
                    pass

        # Union with OUR v81 de novo Top-25 (scored by EXACT 10,226-bit FPNet!)
        for vr, (vsmi, vik, _) in enumerate(v81_ranked_by_mid.get(ms, [])[:25], 1):
            if vik in union_m:
                union_m[vik]["in_v81"] = True
                union_m[vik]["v81_rank"] = min(int(union_m[vik]["v81_rank"]), vr)
            else:
                form_s, mw, _, c_smi = get_formula_mw_k14(vsmi, parse_candidate_fn=parse_candidate_fn)
                if not c_smi:
                    continue
                fvec = compute_fpnet_bits(c_smi, fp_bits)
                fp_s = float(fvec @ zm) if fvec is not None else -1e9
                fp_ll_s = float(fvec @ zm_ll) if fvec is not None else -1e9
                ppm = 1e6 * (mw - nm) / nm if (mw is not None and nm > 0) else 999.0
                union_m[vik] = dict(
                    ik=vik, smi=c_smi, fp_sc=fp_s, fp_ll=fp_ll_s, mass=mw or 0.0, ppm=ppm, formula=form_s,
                    in_pool=False, pool_src=0, in_v81=True, v81_rank=vr, in_pcl=False,
                )

        # Union with v82 spectral library hits (so C2MS-v3 & DCA also score them!)
        if v82_hits_by_mid is not None:
            for h in v82_hits_by_mid.get(ms, [])[:5]:
                hk = h["k14"]
                if hk not in union_m:
                    hsmi = h["smi"]
                    form_s, mw, _, c_smi = get_formula_mw_k14(hsmi, parse_candidate_fn=parse_candidate_fn)
                    if not c_smi:
                        continue
                    fvec = compute_fpnet_bits(c_smi, fp_bits)
                    fp_s = float(fvec @ zm) if fvec is not None else -1e9
                    fp_ll_s = float(fvec @ zm_ll) if fvec is not None else -1e9
                    ppm = 1e6 * (mw - nm) / nm if (mw is not None and nm > 0) else 999.0
                    union_m[hk] = dict(
                        ik=hk, smi=c_smi, fp_sc=fp_s, fp_ll=fp_ll_s, mass=mw or 0.0, ppm=ppm, formula=form_s,
                        in_pool=False, pool_src=0, in_v81=False, v81_rank=999, in_pcl=False,
                    )
        unions[ms] = union_m

    del pm, pfp; gc.collect()
    audit['pc105m_wall_sec'] = round(pc105m_elapsed_s, 1)
    audit['pc105m_skipped_t1'] = int(pc105m_skipped_t1)
    audit['pc105m_budget_stops'] = int(pc105m_budget_stops)
    audit['congener_mols'] = int(congener_mols)
    audit['congener_added'] = int(congener_added)
    audit['vt0_ps_mols'] = int(vt0_ps_mols)
    audit['vt0_ps_added'] = int(vt0_ps_added)

    # 6. Auto-discover & run ALL mounted public `SpectrumCandidateModel` checkpoints (`v1, v80, v2, x1full`)!
    scorer_ckpts: List[Tuple[str, Path, dict]] = []
    seen_sc = set()
    for pt_str in _find_files(roots, "final_model.pt") + _find_files(roots, "best_validation_model.pt"):
        pt = Path(pt_str)
        if "kit_staged" in pt.parts:
            continue
        # Prefer `final_model.pt` per parent directory
        if pt.name == "best_validation_model.pt" and (pt.parent / "final_model.pt").exists():
            continue
        cfg_p = pt.parent / "config.json"
        if not cfg_p.exists():
            cfg_p = pt.parent / "config_used.json"
        if not cfg_p.exists():
            continue
        sig = _file_content_sig(pt)
        if sig in seen_sc:
            continue
        try:
            sc_cfg = json.loads(cfg_p.read_text())
            if all(k in sc_cfg for k in ("width", "heads", "layers", "embedding", "fp_bits", "max_peaks")):
                scorer_ckpts.append((pt.parent.name, pt, sc_cfg))
                seen_sc.add(sig)
        except Exception:
            continue

    # Precompute Morgan-2 bit vectors once for all unique union SMILES!
    if scorer_ckpts:
        for ms, um in unions.items():
            for c in um.values():
                c["pub_sc_list"] = []
        for s_name, pt, sc_cfg in scorer_ckpts:
            try:
                net = SpectrumCandidateModel(sc_cfg).to(dev)
                obj = torch.load(pt, map_location=dev, weights_only=True)
                net.load_state_dict(obj["state_dict"]); net.eval()
                audit["pub_scorers"].append(s_name)
                mpk = int(sc_cfg["max_peaks"]); fb = int(sc_cfg["fp_bits"])
                temp = float(sc_cfg["temperature"]); fpw = float(sc_cfg["fp_score_weight"])
                for ms, um in unions.items():
                    if not um:
                        continue
                    recs = []
                    for s in mol_scan_dicts.get(ms, []):
                        mz, it = s["mz"], s["it"]
                        keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
                        mz, it = mz[keep], it[keep]
                        if len(mz) == 0:
                            continue
                        ix = np.argsort(-it, kind="stable")[:mpk]; ix = ix[np.argsort(mz[ix], kind="stable")]
                        mz, it = mz[ix], it[ix]; it = it / it.max()
                        arr = np.zeros((mpk, 4), np.float32)
                        arr[:len(mz)] = np.stack([mz / 1000.0, np.sqrt(it), np.log1p(100.0 * it) / math.log(101.0), (s["prec"] - mz) / 1000.0], 1)
                        pol = 1.0 if s["mode"] == "positive" else -1.0
                        ce_v = float(s["ce"]); kn = 1.0 if ce_v > 0 else 0.0
                        meta_v = np.array([s["prec"] / 1000.0, np.clip(ce_v, 0.0, 500.0) / 100.0, kn, pol], np.float32)
                        ad_i = SCORER_ADDUCTS.index(s["adduct"]) + 1 if s["adduct"] in SCORER_ADDUCTS else 0
                        recs.append((arr, len(mz), meta_v, ad_i))
                    if not recs:
                        continue
                    tp = torch.as_tensor(np.array([r[0] for r in recs]), device=dev, dtype=torch.float32)
                    tn = torch.as_tensor(np.array([r[1] for r in recs]), device=dev, dtype=torch.long)
                    tm = torch.as_tensor(np.array([r[2] for r in recs]), device=dev, dtype=torch.float32)
                    ta = torch.as_tensor(np.array([r[3] for r in recs]), device=dev, dtype=torch.long)
                    z_s, p_s = net.encode_spectra(tp, tn, tm, ta)
                    z_s = z_s.mean(0); p_s = p_s.mean(0)
                    iks = list(um.keys()); fps_v, vidx = [], []
                    for j, k in enumerate(iks):
                        smi = um[k]["smi"]
                        if smi not in _M2_CACHE:
                            mol = Chem.MolFromSmiles(smi)
                            if mol is not None:
                                Chem.RemoveStereochemistry(mol)
                                _M2_CACHE[smi] = _M2_GEN.GetFingerprintAsNumPy(mol).astype(np.float32)
                            else:
                                _M2_CACHE[smi] = None
                        if _M2_CACHE[smi] is not None:
                            vidx.append(j); fps_v.append(_M2_CACHE[smi])
                    if vidx:
                        fp_t = torch.as_tensor(np.array(fps_v), device=dev, dtype=torch.float32)
                        sc_v = ((net.encode_molecules(fp_t) @ z_s) / temp + fpw * (fp_t @ p_s) / fb).cpu().numpy()
                        # Z-score within this molecule before averaging across heterogeneous scorers!
                        fin = sc_v[np.isfinite(sc_v)]
                        mu_s = float(fin.mean()) if len(fin) >= 2 else 0.0
                        sd_s = float(fin.std()) + 1e-6 if len(fin) >= 2 else 1.0
                        for j, val in zip(vidx, sc_v):
                            if np.isfinite(val):
                                um[iks[j]]["pub_sc_list"].append(float(np.clip((val - mu_s) / sd_s, -3.5, 3.5)))
                del net
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception:
                continue
        for ms, um in unions.items():
            for c in um.values():
                ls = c.pop("pub_sc_list", [])
                c["pub_sc_z"] = float(np.mean(ls)) if ls else 0.0
    else:
        for ms, um in unions.items():
            for c in um.values():
                c["pub_sc_z"] = 0.0

    audit["wall_sec"] = round(time.time() - t0, 1)
    return unions, audit


@torch.no_grad()
def score_unions_with_c2ms_v3(
    unions_by_mid: Dict[str, Dict[str, dict]],
    row_indices: np.ndarray,
    row_mol_ids: np.ndarray,
    q_mzs: np.ndarray,
    q_ints: np.ndarray,
    q_offsets: np.ndarray,
    q_lengths: np.ndarray,
    q_features: np.ndarray,
    q_adducts: Optional[np.ndarray],
    q_ce_resolved: Optional[np.ndarray],
    neutral_by_mid: Dict[str, float],
    input_roots: Optional[List[str]] = None,
    device: Optional[torch.device] = None,
    n_cpu_workers: int = 0,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Any]]:
    """Score ALL union candidates (Pool + PubChemLite + vt0 + v81 de novo + v82 library) with OUR multi-polarity `C2MS-v3 SWA`!
    Returns `(c2ms_combo_by_mid, c2ms_cos_by_mid, audit)`."""
    t0 = time.time()
    roots = list(input_roots) if input_roots is not None else ["/kaggle/input"]
    ckpts = _find_files(roots, "c2ms_v3_swa_fp16.pt")
    if not ckpts:
        local_p = Path("results/c2ms_v3_exp/c2ms_v3_swa_fp16.pt")
        if local_p.exists():
            ckpts = [str(local_p)]
    if not ckpts:
        return {}, {}, {"loaded": False, "error": "c2ms_v3_swa_fp16.pt not found"}

    # Ensure `lm.c2ms_v3_physics` is importable from package parent or mounted dataset
    import sys as _sys
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    ckpt_parent = str(Path(ckpts[0]).resolve().parent)
    for cand_sys in (pkg_parent, ckpt_parent):
        if cand_sys not in _sys.path and (Path(cand_sys) / "lm" / "c2ms_v3_physics.py").exists():
            _sys.path.insert(0, cand_sys)
    try:
        from lm.c2ms_v3_physics import load_c2ms_v3_checkpoint, score_pools_with_c2ms_v3
    except Exception as exc:
        return {}, {}, {"loaded": False, "error": f"import lm.c2ms_v3_physics failed: {exc!r}"}

    # CUDA natively supports FP64 buffers; Apple MPS requires CPU fallback for C2MS-v3
    if device is not None and device.type == "cuda":
        c2_dev = device
    elif device is None and torch.cuda.is_available():
        c2_dev = torch.device("cuda:0")
    else:
        c2_dev = torch.device("cpu")

    c2_net = load_c2ms_v3_checkpoint(Path(ckpts[0]), c2_dev)

    active_set = set(unions_by_mid.keys())
    c2_specs: Dict[str, List[dict]] = defaultdict(list)
    for r in row_indices:
        ms = str(row_mol_ids[r])
        if ms not in active_set:
            continue
        a = int(q_offsets[r]); b = a + int(q_lengths[r])
        if b <= a:
            continue
        feat = np.asarray(q_features[r], dtype=np.float32)
        pol = 1.0 if float(feat[0]) > 0.5 else 0.0
        prec = float(feat[1])
        ce_v = float(q_ce_resolved[r]) if (q_ce_resolved is not None and r < len(q_ce_resolved) and np.isfinite(q_ce_resolved[r]) and q_ce_resolved[r] > 0) else float(feat[2])
        if not np.isfinite(ce_v) or ce_v <= 0.0:
            ce_v = 20.0
        add = str(q_adducts[r]) if (q_adducts is not None and r < len(q_adducts)) else ("[M+H]+" if pol > 0.5 else "[M-H]-")
        c2_specs[ms].append({
            "mz": np.asarray(q_mzs[a:b], dtype=np.float32),
            "it": np.asarray(q_ints[a:b], dtype=np.float32),
            "prec": prec,
            "ion_mode": pol,
            "adduct": add,
            "ce_resolved": ce_v,
            "feat": feat,
        })

    c2_pools: Dict[str, Dict[str, dict]] = {}
    neut_map: Dict[str, float] = {}
    for ms, um in unions_by_mid.items():
        if not um or not c2_specs.get(ms):
            continue
        neut_map[ms] = float(neutral_by_mid.get(ms, 0.0))
        c2_pools[ms] = {
            k: {"smiles": str(c["smi"]), "mass": float(c.get("mass", 0.0)), "votes": 1.0, "is_repaired": False}
            for k, c in um.items()
        }

    score_pools_with_c2ms_v3(
        c2_net, c2_pools, c2_specs, c2_dev,
        batch_size=128, neutral_by_mol=neut_map, on_mass_tol_da=0.5, top_fallback=100,
        prefix="c2ms_v3", n_cpu_workers=int(n_cpu_workers),
    )

    c2_combo: Dict[str, Dict[str, float]] = {}
    c2_cos: Dict[str, Dict[str, float]] = {}
    n_cands = 0
    for ms, pool in c2_pools.items():
        cm_d, cs_d = {}, {}
        for k, e in pool.items():
            v = float(e.get("c2ms_v3_combo", float("nan")))
            if np.isfinite(v):
                cm_d[k] = v
                cs_d[k] = float(e.get("c2ms_v3_cos", 0.0))
                n_cands += 1
        c2_combo[ms] = cm_d
        c2_cos[ms] = cs_d

    del c2_net
    if c2_dev.type == "cuda":
        torch.cuda.empty_cache()
    return c2_combo, c2_cos, {
        "loaded": True, "ckpt": Path(ckpts[0]).name, "device": str(c2_dev),
        "mols_scored": len(c2_combo), "cands_scored": n_cands, "wall_sec": round(time.time() - t0, 1),
    }


def _z_clip(d: Dict[str, float], clip: float = 3.5) -> Dict[str, float]:
    vals = np.array([v for v in d.values() if np.isfinite(v) and v > -1e5], dtype=np.float64)
    if len(vals) < 2:
        return {k: 0.0 for k in d}
    mu, sd = float(vals.mean()), float(vals.std()) + 1e-6
    return {k: (float(np.clip((v - mu) / sd, -clip, clip)) if (np.isfinite(v) and v > -1e5) else -clip) for k, v in d.items()}


def _a1_mass_pen(ppm: float) -> float:
    a = abs(ppm)
    return 0.0 if a <= 3.0 else -min(1.0, (a - 3.0) / 8.0)


def _group_z_ddof1(vals: Dict[str, Any], clip: float = 3.5) -> Dict[str, float]:
    """Within-formula sample-std (`ddof=1`) clipped z-score (Stage 3A Tri-Modal Physics winner: +0.0200 CASMI / +0.0256 MRR!)."""
    fin = {k: float(v) for k, v in vals.items() if v is not None and math.isfinite(float(v))}
    if len(fin) < 2:
        return {}
    arr = np.array(list(fin.values()), dtype=np.float64)
    sd = float(arr.std(ddof=1))
    if not (sd > 1e-9):
        return {}
    mu = float(arr.mean())
    return {k: float(np.clip((v - mu) / sd, -clip, clip)) for k, v in fin.items()}


def fuse_v83_union_rankings(
    unions_by_mid: Dict[str, Dict[str, dict]],
    v81_ranked_by_mid: Dict[str, List[Tuple[str, str, str]]],
    c2ms_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    c2ms_cos_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    dca_b8_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    dca_b9_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    dca_b10_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    frnet_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    priors_by_mid: Optional[Dict[str, Dict[str, dict]]] = None,
    n1c_analog_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    cfg_obj: Any = None,
    v82_hits_by_mid: Optional[Dict[str, List[dict]]] = None,
    gl_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    ice_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    aprior_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    npx_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    e180_synth_k14: Optional[set] = None,
) -> Tuple[Dict[str, List[Tuple[str, str, str]]], Dict[str, Dict[str, float]], Dict[str, Any]]:
    """Fuse Multi-FPNet + OUR FPNet-NP-Ext + DreamsFP-D2-NP-Ext + Tri-Modal Forward Physics (OUR C2MS-v3 + GLACIER+N1A + ICEBERG 2.1 FB) + Public Scorers + DocPrior/NP/LOTUS + NPX/APRIOR/E180X + Debiased FRNet + N-1c + v82 Lib + 3-Way Physics Meta-Gate!"""
    use_v87 = bool(getattr(cfg_obj, "use_v87_upgrades", False)) if cfg_obj is not None else False
    use_v88 = bool(getattr(cfg_obj, "use_v88_upgrades", False)) if cfg_obj is not None else False
    w_gl = float(getattr(cfg_obj, "v88_w_glacier", 0.50 if use_v88 else 0.0)) if cfg_obj is not None else 0.0
    w_ice_fb = float(getattr(cfg_obj, "v88_w_ice_fb", 0.40 if use_v88 else 0.0)) if cfg_obj is not None else 0.0
    w_npx = float(getattr(cfg_obj, "v88_w_npx", 0.10 if use_v88 else 0.0)) if cfg_obj is not None else 0.0
    w_ap = float(getattr(cfg_obj, "v88_w_aprior", 0.35 if use_v88 else 0.0)) if cfg_obj is not None else 0.0
    ap_keep1 = bool(getattr(cfg_obj, "v88_aprior_keep1", True)) if cfg_obj is not None else True
    w_e180 = float(getattr(cfg_obj, "v88_w_e180", 0.60 if use_v88 else 0.0)) if cfg_obj is not None else 0.0
    w_fp_default = 1.60 if use_v87 else (1.20 if (cfg_obj is not None and getattr(cfg_obj, "use_v86_dreamsfp", False)) else 1.00)
    w_fp = float(getattr(cfg_obj, "v83_w_fp", w_fp_default)) if cfg_obj is not None else w_fp_default
    if use_v87 and abs(w_fp - 1.00) < 1e-6:
        w_fp = float(getattr(cfg_obj, "v87_w_fp", 1.60))
    elif (not use_v87) and cfg_obj is not None and getattr(cfg_obj, "use_v86_dreamsfp", False) and abs(w_fp - 1.00) < 1e-6:
        w_fp = float(getattr(cfg_obj, "v86_w_fp", 1.20))
    w_c2 = float(getattr(cfg_obj, "v83_w_c2ms", 1.10)) if cfg_obj is not None else 1.10
    w_c2cos = float(getattr(cfg_obj, "v83_w_c2ms_cos", 0.25)) if cfg_obj is not None else 0.25
    w_b10 = float(getattr(cfg_obj, "v83_w_b10", 0.0 if use_v87 else 0.25)) if cfg_obj is not None else (0.0 if use_v87 else 0.25)
    w_b9 = float(getattr(cfg_obj, "v83_w_b9", 0.0 if use_v87 else 0.15)) if cfg_obj is not None else (0.0 if use_v87 else 0.15)
    w_b8 = float(getattr(cfg_obj, "v83_w_b8", 0.0 if use_v87 else 0.15)) if cfg_obj is not None else (0.0 if use_v87 else 0.15)
    if use_v87 and getattr(cfg_obj, "v87_disable_pool_dca", True):
        w_b10 = w_b9 = w_b8 = 0.0
    w_pub = float(getattr(cfg_obj, "v83_w_pub_scorers", 0.25)) if cfg_obj is not None else 0.25
    w_mass = float(getattr(cfg_obj, "v83_w_mass", 0.20)) if cfg_obj is not None else 0.20
    w_fr = float(getattr(cfg_obj, "v85_w_frnet", 0.25)) if (cfg_obj is not None and getattr(cfg_obj, "use_v85_frnet", False)) else 0.0
    fr_debi = float(getattr(cfg_obj, "v85_frnet_train_debi", -0.484)) if cfg_obj is not None else -0.484
    w_n1c = float(getattr(cfg_obj, "v85_w_n1c_analog", 0.25)) if (cfg_obj is not None and getattr(cfg_obj, "use_v85_n1c_analog", False)) else 0.0
    w_pop = float(getattr(cfg_obj, "v87_w_pop" if use_v87 else "v84_w_pop", 0.30 if use_v87 else 0.18)) if (cfg_obj is not None and getattr(cfg_obj, "use_v84_priors", False)) else 0.0
    w_np = float(getattr(cfg_obj, "v87_w_np" if use_v87 else "v84_w_np", 0.25 if use_v87 else 0.15)) if (cfg_obj is not None and getattr(cfg_obj, "use_v84_priors", False)) else 0.0
    w_norg = float(getattr(cfg_obj, "v87_w_norg" if use_v87 else "v84_w_norg", 0.25 if use_v87 else 0.18)) if (cfg_obj is not None and getattr(cfg_obj, "use_v84_priors", False)) else 0.0
    w_lib = float(getattr(cfg_obj, "v87_w_lib", 2.50)) if use_v87 else 0.0
    use_raw_pop = bool(getattr(cfg_obj, "v87_raw_pop", use_v87)) if cfg_obj is not None else use_v87
    use_claw_pc = bool(getattr(cfg_obj, "v87_use_claw_pc_gate", use_v87)) if cfg_obj is not None else use_v87
    claw_s_r1 = float(getattr(cfg_obj, "v87_claw_s_r1", 6.0)) if cfg_obj is not None else 6.0
    claw_pop_r1 = float(getattr(cfg_obj, "v87_claw_pop_r1", 5.0)) if cfg_obj is not None else 5.0
    claw_z_r1 = float(getattr(cfg_obj, "v87_claw_z_r1", 1.5)) if cfg_obj is not None else 1.5
    claw_c2_tol = float(getattr(cfg_obj, "v87_claw_c2_tol", 0.04)) if cfg_obj is not None else 0.04

    dm_gate = bool(getattr(cfg_obj, "v83_use_c2ms_dm_gate", True)) if cfg_obj is not None else True
    c2_r1_gap = float(getattr(cfg_obj, "v83_dm_c2_r1_gap", 0.10)) if cfg_obj is not None else 0.10
    fp_r1_z = float(getattr(cfg_obj, "v83_dm_fp_r1_z", 0.30)) if cfg_obj is not None else 0.30
    c2_r2_gap = float(getattr(cfg_obj, "v83_dm_c2_r2_gap", 0.03)) if cfg_obj is not None else 0.03
    c2_abs_min = float(getattr(cfg_obj, "v83_dm_c2_abs_min", 0.40)) if cfg_obj is not None else 0.40
    p1_weak_c2 = float(getattr(cfg_obj, "v83_dm_p1_weak_c2", 0.30)) if cfg_obj is not None else 0.30
    tail_pos = int(getattr(cfg_obj, "v83_dm_tail_pos", 3)) if cfg_obj is not None else 3

    ranked_out: Dict[str, List[Tuple[str, str, str]]] = dict(v81_ranked_by_mid)
    scores_out: Dict[str, Dict[str, float]] = {}
    stats = {
        "fused_mols": 0, "dm_r1_rescues": 0, "dm_r2_hedges": 0, "vt0_r1_rescues": 0,
        "pc105m_r1_rescues": 0, "pc105m_claw_r1": 0, "pc105m_claw_r2": 0, "empty_pool_fallbacks": 0,
        "gl_fused_mols": 0, "ice_fb_fused_mols": 0, "npx_mols": 0, "ap_mols": 0, "e180_pen_cands": 0,
    }

    for ms, um in unions_by_mid.items():
        if not um:
            continue
        c2m = c2ms_by_mid.get(ms, {}) if c2ms_by_mid is not None else {}
        c2cm = c2ms_cos_by_mid.get(ms, {}) if c2ms_cos_by_mid is not None else {}
        b8m = dca_b8_by_mid.get(ms, {}) if dca_b8_by_mid is not None else {}
        b9m = dca_b9_by_mid.get(ms, {}) if dca_b9_by_mid is not None else {}
        b10m = dca_b10_by_mid.get(ms, {}) if dca_b10_by_mid is not None else {}
        frm = frnet_by_mid.get(ms, {}) if frnet_by_mid is not None else {}
        prm = priors_by_mid.get(ms, {}) if priors_by_mid is not None else {}

        lib_ent_map: Dict[str, float] = {}
        best_lib_ent = 0.0
        if v82_hits_by_mid is not None:
            for h in v82_hits_by_mid.get(ms, []):
                hk = str(h.get("k14", ""))
                he = float(h.get("ent", 0.0))
                if hk and he > lib_ent_map.get(hk, 0.0):
                    lib_ent_map[hk] = he
                if he > best_lib_ent:
                    best_lib_ent = he

        pool_cs = {
            k: c for k, c in um.items()
            if c.get("in_pool", False) or (use_v87 and lib_ent_map.get(k, 0.0) >= 0.55 and abs(float(c.get("ppm", 999.0))) <= 15.0)
        }
        dn_only = {
            k: c for k, c in um.items()
            if (k not in pool_cs) and (c.get("in_v81", False) or c.get("in_vt0", False) or c.get("in_pc105m", False)) and abs(float(c.get("ppm", 999.0))) <= 15.0
        }
        if not pool_cs:
            stats["empty_pool_fallbacks"] += 1
            if dm_gate and dn_only:
                d_arr = np.array([float(c["fp_sc"]) for c in dn_only.values()], dtype=np.float64)
                d_mu, d_sd = float(d_arr.mean()), max(float(d_arr.std()), 1.0)
                def _empty_dm_key(k: str) -> float:
                    c_d = dn_only[k]
                    c2_v = float(c2m.get(k, 0.0))
                    fp_zv = (float(c_d["fp_sc"]) - d_mu) / d_sd
                    pop_b = (
                        0.04 * min(max(0.0, float(c_d.get("pc_pop", 0.0))), 12.0)
                        + 0.08 * math.log1p(max(0, int(c_d.get("pc_lotus_refs", 0))))
                    ) if c_d.get("in_pc105m", False) else 0.0
                    if c_d.get("in_v81", False):
                        cross_b = (0.15 + pop_b) if (c_d.get("in_pc105m", False) or c_d.get("in_vt0", False)) else 0.0
                        return 2.5 * c2_v + 0.35 * fp_zv - 0.14 * (min(int(c_d.get("v81_rank", 15)), 15) - 1) + cross_b
                    if c_d.get("in_pc105m", False):
                        return 2.5 * c2_v + 0.35 * fp_zv + pop_b - 0.14
                    return 2.5 * c2_v + 0.35 * fp_zv - 0.25
                dn_ord0 = sorted(dn_only.keys(), key=_empty_dm_key, reverse=True)
                seen_e, seen_se, fin_e = set(), set(), []
                for k in dn_ord0:
                    smi = str(um[k]["smi"])
                    if (not smi) or (k in seen_e) or (smi in seen_se):
                        continue
                    seen_e.add(k); seen_se.add(smi)
                    tag = "v85_vt0_dm" if um[k].get("in_vt0", False) else ("v86_pc105m" if um[k].get("in_pc105m", False) else "v83_dn_dm")
                    fin_e.append((smi, str(k), tag))
                    if len(fin_e) >= 25:
                        break
                if fin_e:
                    ranked_out[ms] = fin_e
            continue

        fp_vals = {k: float(c["fp_sc"]) for k, c in pool_cs.items()}
        fp_arr = np.array(list(fp_vals.values()), dtype=np.float64)
        fp_mu, fp_sd = float(fp_arr.mean()), float(fp_arr.std()) + 1e-6
        zf = {k: float(np.clip((v - fp_mu) / fp_sd, -3.5, 3.5)) for k, v in fp_vals.items()}
        # Dual-Geometry FPNet/DreamsFP scoring (v7): 50/50 blend of raw dot z-score and exact Bernoulli fp_ll z-score
        # (`clip(zm, +-13.8155)` caps extreme outlier negative logits at InfoNCE scale; +0.0063 InP across 3/3 folds!).
        if all("fp_ll" in c and np.isfinite(float(c["fp_ll"])) for c in pool_cs.values()):
            ll_vals = {k: float(c["fp_ll"]) for k, c in pool_cs.items()}
            if len(ll_vals) >= 2 and float(np.std(list(ll_vals.values()))) > 1e-6:
                zf_ll = _z_clip(ll_vals)
                zf = {k: 0.50 * zf[k] + 0.50 * zf_ll[k] for k in pool_cs}
        # Safe neutral-missing z-scoring (v9 fix: never penalize unscored candidates with -10.0 / -40.0 -> -3.5σ!)
        c2_pres = {k: float(c2m[k]) for k in pool_cs if k in c2m and np.isfinite(float(c2m[k]))} if (w_c2 > 0 and c2m) else {}
        zc2 = _z_clip(c2_pres) if len(c2_pres) >= 2 else {}
        c2c_pres = {k: float(c2cm[k]) for k in pool_cs if k in c2cm and np.isfinite(float(c2cm[k]))} if (w_c2cos > 0 and c2cm) else {}
        zc2c = _z_clip(c2c_pres) if len(c2c_pres) >= 2 else {}

        # Strict Within-Formula z-normalization for 12L DCA (`B8-v2, B9-MR5, B10-MultiSpec`) — neutral 0.0 for missing keys!
        z8, z9, z10 = {}, {}, {}
        if (w_b10 > 0 or w_b9 > 0 or w_b8 > 0):
            by_f: Dict[str, List[str]] = defaultdict(list)
            for k, c in pool_cs.items():
                by_f[str(c.get("formula", ""))].append(k)
            for ks in by_f.values():
                if len(ks) >= 2:
                    for w_d, bm_d, zd_d in ((w_b10, b10m, z10), (w_b9, b9m, z9), (w_b8, b8m, z8)):
                        if w_d > 0 and bm_d:
                            pres_d = {k: float(bm_d[k]) for k in ks if k in bm_d and np.isfinite(float(bm_d[k]))}
                            if len(pres_d) >= 2:
                                zd_d.update(_z_clip(pres_d, 2.5))

        zfr = {}
        rfr: Dict[str, float] = {}
        fr_sd = 0.0
        if w_fr > 0 and frm:
            for k, c in pool_cs.items():
                v = float(frm.get(k, float("nan")))
                if np.isfinite(v):
                    if c.get("pool_src", 0) in (1, 3):
                        v = v - fr_debi  # Removes -0.484 train_src calibration bias (`heliosli` fix!)
                    rfr[k] = v
            if len(rfr) >= 2:
                zfr = _z_clip(rfr)
                fr_sd = float(np.std(list(rfr.values()))) + 1e-6

        zpop = {}
        znorg = {}
        if w_pop > 0 and prm:
            if use_raw_pop:
                # `pop` in pool_popularity.csv is ALREADY `log1p_substances + log1p_pubmed` (eliminate double-log compression!)
                zpop = _z_clip({k: min(18.0, max(0.0, float(prm.get(k, {}).get("pop", 0.0)))) for k in pool_cs})
            else:
                zpop = _z_clip({k: math.log1p(max(0.0, float(prm.get(k, {}).get("pop", 0.0)))) for k in pool_cs})
        if w_norg > 0 and prm:
            znorg = _z_clip({k: math.log1p(max(0.0, float(prm.get(k, {}).get("n_org", 0.0)))) for k in pool_cs})

        zn1c = {}
        if w_n1c > 0 and n1c_analog_by_mid is not None:
            n1m = n1c_analog_by_mid.get(ms, {})
            if n1m:
                n1_p = {k: float(n1m.get(k, 0.0)) for k in pool_cs}
                if max(n1_p.values()) > 0.15:
                    zn1c = _z_clip(n1_p)

        # v88 Tri-Modal Forward MS/MS Physics (Stage 3A winner: within-formula ddof=1 GLACIER+N1A + ICEBERG 2.1 fallback!)
        zgl, zic = {}, {}
        if (w_gl > 0 or w_ice_fb > 0) and (gl_by_mid is not None or ice_by_mid is not None):
            gd_m = (gl_by_mid or {}).get(ms, {})
            id_m = (ice_by_mid or {}).get(ms, {})
            if gd_m or id_m:
                by_f_ph: Dict[str, List[str]] = defaultdict(list)
                for k, c in pool_cs.items():
                    by_f_ph[str(c.get("formula", ""))].append(k)
                for ks in by_f_ph.values():
                    if len(ks) < 2:
                        continue
                    gv = {k: gd_m.get(str(pool_cs[k]["smi"])) for k in ks}
                    iv = {k: id_m.get(str(pool_cs[k]["smi"])) for k in ks}
                    hg = sum(v is not None and math.isfinite(float(v)) for v in gv.values()) >= 2
                    hi = sum(v is not None and math.isfinite(float(v)) for v in iv.values()) >= 2
                    if w_gl > 0 and hg:
                        zgl.update(_group_z_ddof1(gv, 3.5))
                    elif w_ice_fb > 0 and hi:
                        zic.update(_group_z_ddof1(iv, 3.5))
                if zgl:
                    stats["gl_fused_mols"] += 1
                if zic:
                    stats["ice_fb_fused_mols"] += 1

        # v88 Bio-Ionization Priors (NPX + Polarity-Aware APRIOR + E180X synthetic penalty!)
        zap: Dict[str, float] = {}
        if w_ap > 0 and aprior_by_mid is not None:
            apm = aprior_by_mid.get(ms, {})
            ap_p = {k: float(apm[k]) for k in pool_cs if k in apm and np.isfinite(float(apm[k]))}
            if len(ap_p) >= 2 and len(set(ap_p.values())) >= 2:
                zap = _z_clip(ap_p, 3.5)
                stats["ap_mols"] += 1
        npxm = (npx_by_mid or {}).get(ms, {}) if w_npx > 0 else {}
        if npxm:
            stats["npx_mols"] += 1

        sc: Dict[str, float] = {}
        for k, c in pool_cs.items():
            s = w_fp * zf[k] + w_mass * _a1_mass_pen(float(c.get("ppm", 0.0))) + w_pub * float(c.get("pub_sc_z", 0.0))
            if zc2: s += w_c2 * zc2.get(k, 0.0)
            if zc2c: s += w_c2cos * zc2c.get(k, 0.0)
            if zgl: s += w_gl * zgl.get(k, 0.0)
            if zic: s += w_ice_fb * zic.get(k, 0.0)
            if z10: s += w_b10 * z10.get(k, 0.0)
            if z9:  s += w_b9 * z9.get(k, 0.0)
            if z8:  s += w_b8 * z8.get(k, 0.0)
            if zfr: s += w_fr * zfr.get(k, 0.0)
            if zn1c: s += w_n1c * zn1c.get(k, 0.0)
            if zpop: s += w_pop * zpop.get(k, 0.0)
            if znorg: s += w_norg * znorg.get(k, 0.0)
            if w_np > 0 and prm:
                s += w_np * (1.0 if prm.get(k, {}).get("in_npk", 0) else 0.0)
            if w_lib > 0 and k in lib_ent_map:
                s += w_lib * max(0.0, float(lib_ent_map[k]) - 0.45)
            if w_npx > 0 and k in npxm:
                s += w_npx * float(npxm[k])
            if w_e180 > 0 and e180_synth_k14 and (str(k)[:14] in e180_synth_k14):
                s -= w_e180
                stats["e180_pen_cands"] += 1
            if w_ap > 0 and zap and (not ap_keep1):
                s += w_ap * zap.get(k, 0.0)
            sc[k] = s

        pool_ord = sorted(pool_cs.keys(), key=lambda k: sc[k], reverse=True)
        if w_ap > 0 and zap and ap_keep1 and len(pool_ord) >= 3:
            # Rank-1-safe APRIOR (protects Rank-1 winner while sharpening Ranks 2..25 with 4-adduct physics!)
            pool_ord = [pool_ord[0]] + sorted(pool_ord[1:], key=lambda k: sc[k] + w_ap * zap.get(k, 0.0), reverse=True)
        scores_out[ms] = sc

        def _entry(k: str, tag: str) -> Tuple[str, str, str]:
            c = um[k]
            return (str(c["smi"]), str(k), tag)

        if (not dm_gate) or (not dn_only):
            seen_ik0, seen_smi0, fin0 = set(), set(), []
            for k in pool_ord:
                smi = str(um[k]["smi"])
                if (not smi) or (k in seen_ik0) or (smi in seen_smi0):
                    continue
                seen_ik0.add(k); seen_smi0.add(smi)
                fin0.append((smi, str(k), "v83_pcl" if pool_cs[k].get("in_pcl") else "v83_pool"))
                if len(fin0) >= 25:
                    break
            ranked_out[ms] = fin0
            stats["fused_mols"] += 1
            continue

        # 3-Way C2MS-v3 + CLAW/v19 Physics Meta-Gate (Curated Pool vs 105.9M PubChem vs OUR v81 De Novo & 47.7M vt0!)
        p1_k = pool_ord[0]
        p1 = pool_cs[p1_k]
        p1_c2 = float(c2m.get(p1_k, -10.0))
        if len(pool_cs) < 3 or fp_sd < 1.0:
            u_fp_arr = np.array([float(c["fp_sc"]) for c in um.values()], dtype=np.float64)
            dm_fp_mu, dm_fp_sd = float(u_fp_arr.mean()), max(float(u_fp_arr.std()), 1.0)
        else:
            dm_fp_mu, dm_fp_sd = fp_mu, fp_sd
        def _dm_rank_key(k: str) -> float:
            c_d = dn_only[k]
            c2_v = float(c2m.get(k, 0.0))
            fp_zv = (float(c_d["fp_sc"]) - dm_fp_mu) / dm_fp_sd
            pop_b = (
                0.04 * min(max(0.0, float(c_d.get("pc_pop", 0.0))), 18.0)
                + 0.08 * math.log1p(max(0, int(c_d.get("pc_lotus_refs", 0))))
            ) if c_d.get("in_pc105m", False) else 0.0
            if c_d.get("in_v81", False):
                cross_b = (0.15 + pop_b) if (c_d.get("in_pc105m", False) or c_d.get("in_vt0", False)) else 0.0
                return 2.5 * c2_v + 0.35 * fp_zv - 0.14 * (min(int(c_d.get("v81_rank", 15)), 15) - 1) + cross_b
            if c_d.get("in_pc105m", False):
                return 2.5 * c2_v + 0.35 * fp_zv + pop_b - 0.14
            return 2.5 * c2_v + 0.35 * fp_zv - 0.25
        dn_ord = sorted(dn_only.keys(), key=_dm_rank_key, reverse=True)
        d1_k = dn_ord[0]
        d1 = dn_only[d1_k]
        d1_c2 = float(c2m.get(d1_k, -10.0))
        c2_gap = d1_c2 - p1_c2
        fp_z_gap = (float(d1["fp_sc"]) - float(p1["fp_sc"])) / dm_fp_sd
        d1_fr = float(frm.get(d1_k, float("nan"))) if frm else float("nan")
        if fr_sd > 0.0 and (p1_k in rfr) and np.isfinite(d1_fr):
            fr_z_gap = float(np.clip((d1_fr - float(rfr[p1_k])) / fr_sd, -3.0, 3.0))
        else:
            fr_z_gap = 0.0
        # Strict rank-1 consensus check (v6 fix: v81_rank==2 in pool must NOT block v81_rank==1 Dark-Matter!)
        p1_cons = bool(p1.get("in_v81", False) and int(p1.get("v81_rank", 999)) == 1)
        eff_c2_gap = c2_r1_gap - (0.04 if (p1_weak_c2 > 0.0 and p1_c2 < p1_weak_c2) else 0.0)
        eff_fp_gap = fp_r1_z - (0.20 if (p1_weak_c2 > 0.0 and p1_c2 < p1_weak_c2) else 0.0)
        joint_ev = 3.5 * c2_gap + 0.35 * min(fp_z_gap, 3.0) + 0.25 * fr_z_gap
        r1_fire = (
            (not p1_cons)
            and (d1_c2 >= c2_abs_min)
            and (
                ((c2_gap >= eff_c2_gap) and (fp_z_gap >= eff_fp_gap))
                or ((c2_gap >= 0.05) and (fp_z_gap >= 0.0) and (joint_ev >= 0.85))
            )
        )

        # Path B (v9 / v87): C2MS-v3-Verified CLAW/v19 105.9M PubChem Promotion Gate!
        # Calibrated on 246 np_panel natural products: S_pc > 6.0 & pop >= 5.0 & z >= 1.5 achieves 0.0% InPool FP & 60.6% OutOfPool TP @ 100.0% prec,
        # further protected here by OUR C2MS-v3 forward MS/MS physics veto (pc1_c2 >= p1_c2 - 0.04 & pc1_c2 >= 0.25)!
        pc1_k = None; claw_r1 = False; claw_r2 = False
        if use_claw_pc and (not p1_cons) and (best_lib_ent < 0.75):
            pc_cands = [k for k, c in dn_only.items() if c.get("in_pc105m", False) and ("pc_S" in c)]
            if pc_cands:
                pc1_k = max(pc_cands, key=lambda k: float(dn_only[k].get("pc_S", -1e9)))
                pc1 = dn_only[pc1_k]
                pc1_S = float(pc1.get("pc_S", -1e9))
                pc1_pop = float(pc1.get("pc_pop", 0.0))
                pc1_z = float(pc1.get("pc_z", -1e9))
                pc1_c2 = float(c2m.get(pc1_k, -10.0))
                c2_ok = (pc1_c2 >= 0.25) and (pc1_c2 >= p1_c2 - claw_c2_tol)
                if c2_ok and (pc1_S > claw_s_r1) and (pc1_pop >= claw_pop_r1) and (pc1_z >= claw_z_r1):
                    # Preserve OUR v81 de novo priority if Path A already fired for an even stronger v81 structure!
                    if not (r1_fire and d1.get("in_v81", False) and (d1_c2 > pc1_c2 + 0.03)):
                        claw_r1 = True
                elif c2_ok and (pc1_S > claw_s_r1 - 1.0) and (pc1_pop >= claw_pop_r1 - 1.0) and (pc1_z >= claw_z_r1):
                    claw_r2 = True

        if claw_r1 and pc1_k is not None:
            stats["pc105m_claw_r1"] += 1
            stats["pc105m_r1_rescues"] += 1
            dn_rest = [k for k in dn_ord if k != pc1_k]
            order_ks = [pc1_k] + pool_ord[:1] + dn_rest[:6] + pool_ord[1:]
            scores_out[ms][pc1_k] = sc[p1_k] + max(0.30, 0.10 * (float(dn_only[pc1_k].get("pc_S", 6.0)) - 5.0))
        elif r1_fire:
            stats["dm_r1_rescues"] += 1
            if d1.get("in_vt0", False):
                stats["vt0_r1_rescues"] += 1
            elif d1.get("in_pc105m", False):
                stats["pc105m_r1_rescues"] += 1
            order_ks = [d1_k] + pool_ord[:1] + dn_ord[1:7] + pool_ord[1:]
            scores_out[ms][d1_k] = sc[p1_k] + max(0.25, c2_gap)
        elif claw_r2 and pc1_k is not None:
            stats["pc105m_claw_r2"] += 1
            dn_rest = [k for k in dn_ord if k != pc1_k]
            order_ks = [p1_k, pc1_k] + pool_ord[1:2] + dn_rest[:6] + pool_ord[2:]
        elif (not p1_cons) and (d1_c2 >= c2_abs_min - 0.10) and (c2_gap >= c2_r2_gap) and (fp_z_gap >= fp_r1_z - 0.5):
            stats["dm_r2_hedges"] += 1
            order_ks = [p1_k, d1_k] + pool_ord[1:2] + dn_ord[1:7] + pool_ord[2:]
        else:
            order_ks = pool_ord[:tail_pos] + dn_ord[:7] + pool_ord[tail_pos:]

        seen_ik, seen_smi, fin = set(), set(), []
        for k in order_ks:
            smi = str(um[k]["smi"])
            if k in seen_ik or smi in seen_smi:
                continue
            seen_ik.add(k); seen_smi.add(smi)
            if not um[k].get("in_pool", False):
                if um[k].get("in_vt0", False):
                    tag = "v85_vt0_dm"
                elif um[k].get("in_pc105m", False):
                    tag = "v86_pc105m"
                else:
                    tag = "v83_dn_dm"
            else:
                tag = "v83_pcl" if um[k].get("in_pcl") else "v83_pool"
            fin.append((smi, k, tag))
            if len(fin) >= 25:
                break
        ranked_out[ms] = fin
        stats["fused_mols"] += 1

    return ranked_out, scores_out, stats
