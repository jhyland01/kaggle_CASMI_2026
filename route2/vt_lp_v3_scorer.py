"""100% MIT On-the-Fly Stage-2 Learned Route Prior (`vt_lp_mit_v3`) for `casmi26-vt0`.

MIT License — Team Molecool bois (Johnathon Hyland & Thomas Jones).
Algorithmic design & feature specification credit: `ishankarnick/casmi26-vt-training-code` (MIT License).
Trained strictly on public candidate-pool leave-one-out derivatives (`pool_meta.parquet`,
`casmi26-vt0`, `casmi26-vtpid`, `pool_popularity.csv` CID cutoff, RDKit Contrib `NP_Score`).
ZERO `vt_pc` synthetic PubChem leakage in labels or features; ZERO spectra; ZERO banned data.
"""
from __future__ import annotations

import gzip
import math
import os
import pickle
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

PATS = {
    "phenol": "c[OX2H]",
    "alcohol": "[CX4][OX2H]",
    "ome_ar": "c[OX2][CH3]",
    "ome_al": "[CX4][OX2][CH3]",
    "ester": "[CX3](=O)[OX2][#6]",
    "acid": "[CX3](=O)[OX2H1,OX1-]",
    "ketone": "[#6][CX3](=O)[#6]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "acetal": "[CX4]([OX2])[OX2]",
    "amide": "[CX3](=O)[NX3]",
    "amine": "[NX3;H2,H1;!$(NC=O)]",
    "nme": "[NX3][CH3]",
    "olefin": "[CX3]=[CX3]",
    "epoxide": "C1OC1",
    "sulfate": "OS(=O)(=O)[OH,O-]",
    "halogen": "[F,Cl,Br,I]",
    "nitro": "[N+](=O)[O-]",
    "acetyl": "[OX2,NX3]C(=O)[CH3]",
    "enol_ether": "[CX3]=[CX3][OX2]",
    "peroxide": "[OX2][OX2]",
    "gemdiol": "[CX4]([OH])[OH]",
    "hemiacetal": "[CX4]([OX2H])[OX2][#6]",
    "aromatic_n": "n",
    "quat_c": "[CX4]([#6])([#6])([#6])[#6]",
    "ortho_dioxy": "c([OX2])c[OX2]",
    "cooh_ar": "c[CX3](=O)[OX2H1]",
    "enone": "[CX3]=[CX3][CX3]=O",
    "thio": "[#16]",
    "phos": "[#15]",
    "vinyl_oh": "[CX3]=[CX3][OX2H]",
}

NAMES: List[str] = [
    "np_score", "np_conf", "heavy", "rings", "arom_rings", "fsp3", "rot",
    "hbd", "hba", "tpsa", "logp", "n_O", "n_N", "n_C", "stereo",
    "spiro", "bridge", "max_ring", "charge", "hetero_ratio",
    "ring_atoms_frac", "n_frag",
] + ["n_" + k for k in PATS]

DELTA: List[str] = [
    "np_score", "heavy", "n_O", "n_N", "rings", "logp", "tpsa", "fsp3",
    "stereo", "n_alcohol", "n_phenol", "n_ome_ar", "n_ester", "n_acetal",
]
DI: List[int] = [NAMES.index(k) for k in DELTA]
PAR_KEYS: Tuple[str, ...] = ("np_score", "heavy", "fsp3", "rings")
PAR_IN_DELTA: List[int] = [DELTA.index(k) for k in PAR_KEYS]

FEATS_125: List[str] = (
    ["mass", "n_par", "n_par_early", "n_tf", "tf"]
    + [f"tf{t}" for t in range(45)]
    + ["par_src", "par_late", "par_kids", "par_kids_known", "par_known_frac"]
    + ["par_" + k for k in PAR_KEYS]
    + ["d_" + k for k in DELTA]
    + NAMES
)
assert len(NAMES) == 52 and len(DELTA) == 14 and len(FEATS_125) == 125

PAR_EXTRA_14: Tuple[str, ...] = (
    "pop", "log1p_pubmed", "log1p_substances", "log1p_patents",
    "np_lotus", "np_npatlas", "np_coconut",
    "src_spectral_library", "src_natural_product", "src_metabolite_pathway",
    "src_chebi", "src_lipidmaps", "src_drug", "src_wikidata",
)

EARLY_RATE_DEFAULT = 0.8338  # Fraction of 710,701 pool parents with 0 < CID < 160M

_RD_STATE = {}


def _init_rdkit(np_model_path: Optional[str] = None) -> None:
    if _RD_STATE.get("ready"):
        return
    from rdkit import Chem, RDLogger
    from rdkit.Chem import RDConfig, rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    cand_paths = []
    if np_model_path:
        cand_paths.append(np_model_path)
        if os.path.isdir(np_model_path):
            cand_paths.append(os.path.join(np_model_path, "publicnp.model.gz"))
            cand_paths.append(os.path.join(np_model_path, "publicnp.model"))
    cand_paths.append(os.path.join(RDConfig.RDContribDir, "NP_Score", "publicnp.model.gz"))
    cand_paths.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "publicnp.model.gz"))
    cand_paths.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "publicnp.model"))
    model_path = next((p for p in cand_paths if p and os.path.isfile(p)), None)
    if model_path is None:
        raise FileNotFoundError(f"publicnp.model(.gz) not found in {cand_paths}")
    with open(model_path, "rb") as raw_f:
        magic = raw_f.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(model_path, "rb") as f:
            _RD_STATE["np"] = pickle.load(f)
    else:
        with open(model_path, "rb") as f:
            _RD_STATE["np"] = pickle.load(f)
    _RD_STATE["pats"] = [Chem.MolFromSmarts(v) for v in PATS.values()]
    _RD_STATE["fpg"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    _RD_STATE["ready"] = True


def _np_score(m) -> Tuple[float, float]:
    from rdkit.Chem import rdMolDescriptors as rd

    fs = _RD_STATE["np"]
    fp = rd.GetMorganFingerprint(m, 2).GetNonzeroElements()
    sc = 0.0
    hit = 0
    for b in fp:
        v = fs.get(b, 0)
        if v:
            hit += 1
        sc += v
    n = m.GetNumAtoms()
    sc /= max(n, 1)
    conf = hit / max(len(fp), 1)
    if sc > 4.0:
        sc = 4.0 + math.log10(sc - 4.0 + 1.0)
    elif sc < -4.0:
        sc = -4.0 - math.log10(-4.0 - sc + 1.0)
    return sc, conf


def extract_one(smi: str, need_fp: bool = True, need_noiso: bool = False):
    from rdkit import Chem
    from rdkit.Chem import Crippen, rdMolDescriptors as rd

    if not _RD_STATE.get("ready"):
        _init_rdkit()
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return (None, None, "") if need_noiso else (None, None)
    try:
        s, c = _np_score(m)
        ri = m.GetRingInfo()
        n = m.GetNumHeavyAtoms()
        el = [a.GetAtomicNum() for a in m.GetAtoms()]
        nO = el.count(8)
        nN = el.count(7)
        nC = el.count(6)
        f = [
            s, c, n, ri.NumRings(), rd.CalcNumAromaticRings(m),
            rd.CalcFractionCSP3(m), rd.CalcNumRotatableBonds(m),
            rd.CalcNumHBD(m), rd.CalcNumHBA(m), rd.CalcTPSA(m),
            Crippen.MolLogP(m), nO, nN, nC,
            len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)),
            rd.CalcNumSpiroAtoms(m), rd.CalcNumBridgeheadAtoms(m),
            max((len(r) for r in ri.AtomRings()), default=0),
            Chem.GetFormalCharge(m),
            (n - nC) / max(n, 1),
            sum(1 for a in m.GetAtoms() if a.IsInRing()) / max(n, 1),
            smi.count(".") + 1,
        ]
        f.extend(len(m.GetSubstructMatches(p, maxMatches=30)) for p in _RD_STATE["pats"])
        desc = np.asarray(f, dtype=np.float32)
        if need_fp:
            fp = np.zeros(1024, dtype=np.uint8)
            idx = list(_RD_STATE["fpg"].GetFingerprint(m).GetOnBits())
            fp[idx] = 1
            fp_pack = np.packbits(fp)
        else:
            fp_pack = None
        if need_noiso:
            noiso = Chem.MolToSmiles(m, isomericSmiles=False)
            return desc, fp_pack, noiso
        return desc, fp_pack
    except Exception:
        return (None, None, "") if need_noiso else (None, None)


def extract_batch(
    smiles: Sequence[str],
    need_fp: bool = True,
    need_noiso: bool = False,
    np_model_path: Optional[str] = None,
):
    """Pure RDKit batch extractor (safe inside forked worker processes; zero torch/LGB)."""
    _init_rdkit(np_model_path)
    n = len(smiles)
    D = np.full((n, len(NAMES)), np.nan, dtype=np.float32)
    F = np.zeros((n, 128), dtype=np.uint8) if need_fp else None
    noiso = [""] * n if need_noiso else None
    for i, s in enumerate(smiles):
        res = extract_one(s, need_fp=need_fp, need_noiso=need_noiso)
        if need_noiso:
            d, f, ns = res
            noiso[i] = ns
        else:
            d, f = res
        if d is not None:
            D[i] = d
            if need_fp and f is not None:
                F[i] = f
    if need_noiso:
        return D, F, noiso
    return D, F


def build_features_125(
    mass: np.ndarray,
    n_par: np.ndarray,
    tfmask: np.ndarray,
    pid: np.ndarray,
    prod_desc: np.ndarray,
    pool_desc_14: np.ndarray,
    par_src: np.ndarray,
    par_late: np.ndarray,
    kids: np.ndarray,
    known: np.ndarray,
    is_pos: Optional[np.ndarray] = None,
    early_rate: float = EARLY_RATE_DEFAULT,
) -> np.ndarray:
    """Build exact 125-dim float32 feature matrix identically for train and Kaggle Stage-2 test.

    ZERO `vt_pc` features. `n_par_early` is exact on 98.9% of rows (`n_par == 1`) and uses an
    identical expectation formula on `n_par > 1` for both train and test to guarantee zero skew.
    """
    mass_f = np.asarray(mass, dtype=np.float32)
    npar_f = np.asarray(n_par, dtype=np.float32)
    tfm = np.asarray(tfmask, dtype=np.uint64)
    pid_i = np.clip(np.asarray(pid, dtype=np.int64), 0, len(par_src) - 1)
    d = np.asarray(prod_desc, dtype=np.float32)

    bits = ((tfm[:, None] >> np.arange(45, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.float32)
    n_tf = bits.sum(axis=1)
    tf_first = np.argmax(bits > 0.0, axis=1).astype(np.float32)

    late_p = np.asarray(par_late[pid_i], dtype=np.float32)
    par_early_1 = 1.0 - late_p
    n_par_early = np.where(npar_f <= 1.0, par_early_1, par_early_1 + float(early_rate) * (npar_f - 1.0)).astype(np.float32)

    kids_p = np.asarray(kids[pid_i], dtype=np.float32)
    known_p = np.asarray(known[pid_i], dtype=np.float32)
    if is_pos is not None:
        known_p = np.maximum(known_p - np.asarray(is_pos, dtype=np.float32), 0.0)
    known_frac = known_p / np.maximum(kids_p, 1.0)

    P14 = np.asarray(pool_desc_14[pid_i], dtype=np.float32)
    par_4 = P14[:, PAR_IN_DELTA]
    deltas = d[:, DI] - P14

    cols = [
        mass_f[:, None],
        npar_f[:, None],
        n_par_early[:, None],
        n_tf[:, None],
        tf_first[:, None],
        bits,
        np.asarray(par_src[pid_i], dtype=np.float32)[:, None],
        late_p[:, None],
        kids_p[:, None],
        known_p[:, None],
        known_frac[:, None],
        par_4,
        deltas,
        d,
    ]
    X = np.concatenate(cols, axis=1).astype(np.float32, copy=False)
    return X


class Stage2PriorBundle:
    """Loads compact MIT `vt_lp_mit_v3`/`v4` artifacts (LightGBM + pure-NumPy MLP3 + optional ResLN3) — ZERO PyTorch/OpenMP conflict."""

    def __init__(self, bundle_dir: str, device: str = "cpu", num_threads: int = 4):
        import json
        import lightgbm as lgb

        self.bundle_dir = bundle_dir
        self.device = device
        self.num_threads = int(num_threads)
        cfg_v4 = os.path.join(bundle_dir, "vt_lp_mit_v4_meta.json")
        cfg_v3 = os.path.join(bundle_dir, "vt_lp_mit_v3_meta.json")
        cfg_path = cfg_v4 if os.path.isfile(cfg_v4) else cfg_v3
        self.meta = json.load(open(cfg_path, "r")) if os.path.isfile(cfg_path) else {}
        self.shift_lgb = float(self.meta.get("shift_lgb", -0.4700))
        self.shift_mlp = float(self.meta.get("shift_mlp", 0.0))
        self.w_lgb = float(self.meta.get("w_lgb", 0.5))
        self.early_rate = float(self.meta.get("early_rate", EARLY_RATE_DEFAULT))
        self.np_model_path = os.path.join(bundle_dir, "publicnp.model.gz")
        if not os.path.isfile(self.np_model_path):
            self.np_model_path = None

        self.pool_desc_14 = np.load(os.path.join(bundle_dir, "pool_desc_14_fp16.npy"))
        ps = np.load(os.path.join(bundle_dir, "pool_parent_stats.npz"))
        self.par_src = ps["par_src"]
        self.par_late = ps["par_late"]
        self.kids = ps["kids"]
        self.known = ps["known"]

        # Optional 14 public PubChem/NP parent metadata columns for v4 139-feature LightGBM
        self.pool_parent_14 = None
        p14_p = os.path.join(bundle_dir, "pool_parent_14.npz")
        pmeta_p = os.path.join(bundle_dir, "pool_parent_meta.npz")
        if os.path.isfile(p14_p):
            z14 = np.load(p14_p)
            self.pool_parent_14 = np.column_stack([z14[c].astype(np.float32) for c in PAR_EXTRA_14]).astype(np.float32)
        elif os.path.isfile(pmeta_p):
            z14 = np.load(pmeta_p)
            self.pool_parent_14 = np.column_stack([z14[c].astype(np.float32) for c in PAR_EXTRA_14]).astype(np.float32)

        lgb_v4_p = os.path.join(bundle_dir, "vt_lp_mit_v4_lgb.txt")
        lgb_v3_p = os.path.join(bundle_dir, "vt_lp_mit_v3_lgb.txt")
        use_v4_lgb = os.path.isfile(lgb_v4_p) and (self.pool_parent_14 is not None)
        lgb_path = lgb_v4_p if use_v4_lgb else lgb_v3_p
        self.lgb_model = lgb.Booster(model_file=lgb_path)
        self.lgb_nfeat = int(self.lgb_model.num_feature())
        assert self.lgb_nfeat in (125, 139), f"Unexpected LGB feature count: {self.lgb_nfeat}"
        if self.lgb_nfeat == 139:
            assert self.pool_parent_14 is not None and self.pool_parent_14.shape[1] == 14, "139-feat LGB requires pool_parent_14.npz"

        m_npz = np.load(os.path.join(bundle_dir, "vt_lp_mit_v3_mlps_fp16.npz"))
        self.mu = m_npz["mu"].astype(np.float32)
        self.sd = m_npz["sd"].astype(np.float32)
        n_mlp = int(m_npz["n_mlp"])
        self.mlps = []
        for k in range(n_mlp):
            self.mlps.append((
                np.ascontiguousarray(m_npz[f"W0_{k}"].astype(np.float32).T),
                m_npz[f"b0_{k}"].astype(np.float32),
                np.ascontiguousarray(m_npz[f"W1_{k}"].astype(np.float32).T),
                m_npz[f"b1_{k}"].astype(np.float32),
                np.ascontiguousarray(m_npz[f"W2_{k}"].astype(np.float32).T),
                m_npz[f"b2_{k}"].astype(np.float32),
            ))
        assert len(self.mlps) >= 1, f"No MLPs found in {bundle_dir}/vt_lp_mit_v3_mlps_fp16.npz"

        # Optional v4 Residual LayerNorm-SiLU MLP ensemble (100% pure NumPy, MIT!)
        self.resln_mlps = []
        self.w_resln = float(self.meta.get("w_resln", 0.0))
        res_p = os.path.join(bundle_dir, "vt_lp_mit_v4_resln3_fp16.npz")
        if os.path.isfile(res_p):
            r_npz = np.load(res_p)
            k = 0
            while f"m{k}_fc1_weight" in r_npz:
                self.resln_mlps.append((
                    np.ascontiguousarray(r_npz[f"m{k}_fc1_weight"].astype(np.float32).T),
                    r_npz[f"m{k}_fc1_bias"].astype(np.float32),
                    r_npz[f"m{k}_ln1_weight"].astype(np.float32),
                    r_npz[f"m{k}_ln1_bias"].astype(np.float32),
                    np.ascontiguousarray(r_npz[f"m{k}_fc2_weight"].astype(np.float32).T),
                    r_npz[f"m{k}_fc2_bias"].astype(np.float32),
                    r_npz[f"m{k}_ln2_weight"].astype(np.float32),
                    r_npz[f"m{k}_ln2_bias"].astype(np.float32),
                    np.ascontiguousarray(r_npz[f"m{k}_fc3_weight"].astype(np.float32).T),
                    r_npz[f"m{k}_fc3_bias"].astype(np.float32),
                    r_npz[f"m{k}_ln3_weight"].astype(np.float32),
                    r_npz[f"m{k}_ln3_bias"].astype(np.float32),
                    np.ascontiguousarray(r_npz[f"m{k}_out_weight"].astype(np.float32).T),
                    r_npz[f"m{k}_out_bias"].astype(np.float32),
                ))
                k += 1
            if self.resln_mlps and self.w_resln <= 0.0:
                self.w_lgb = 0.35
                self.w_resln = 0.35
        _w_m = max(0.0, 1.0 - self.w_lgb - self.w_resln)
        print(
            f"[vt_lp_bundle] ver={self.meta.get('version', 'vt_lp_mit_v3')} lgb_nfeat={self.lgb_nfeat} "
            f"n_mlp={len(self.mlps)} n_resln={len(self.resln_mlps)} "
            f"w=(lgb={self.w_lgb:.2f},mlp={_w_m:.2f},resln={self.w_resln:.2f}) dir={bundle_dir}",
            flush=True,
        )

    def score(
        self,
        mass: np.ndarray,
        n_par: np.ndarray,
        tfmask: np.ndarray,
        pid: np.ndarray,
        prod_desc: np.ndarray,
        fp_packed: np.ndarray,
        batch_size: int = 8192,
    ) -> np.ndarray:
        n = len(mass)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        X = build_features_125(
            mass=mass,
            n_par=n_par,
            tfmask=tfmask,
            pid=pid,
            prod_desc=prod_desc,
            pool_desc_14=self.pool_desc_14,
            par_src=self.par_src,
            par_late=self.par_late,
            kids=self.kids,
            known=self.known,
            is_pos=None,
            early_rate=self.early_rate,
        )
        if self.lgb_nfeat == 139:
            pid_i = np.clip(np.asarray(pid, dtype=np.int64), 0, len(self.pool_parent_14) - 1)
            X_lgb = np.concatenate([X, self.pool_parent_14[pid_i]], axis=1).astype(np.float32, copy=False)
        else:
            X_lgb = X
        g = self.lgb_model.predict(X_lgb, raw_score=True, num_threads=self.num_threads).astype(np.float32) + self.shift_lgb
        Xn = np.clip(np.nan_to_num((X - self.mu) / self.sd, nan=0.0), -6.0, 6.0).astype(np.float32)
        def _ln_silu(x: np.ndarray, lw: np.ndarray, lb: np.ndarray) -> np.ndarray:
            m_ = x.mean(axis=1, keepdims=True)
            v_ = x.var(axis=1, keepdims=True)
            z = ((x - m_) / np.sqrt(v_ + 1e-5)) * lw + lb
            return z / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

        m_acc = np.zeros(n, dtype=np.float32)
        r_acc = np.zeros(n, dtype=np.float32) if self.resln_mlps else None
        for j in range(0, n, batch_size):
            xb = Xn[j:j + batch_size]
            fb = np.unpackbits(fp_packed[j:j + batch_size], axis=1).astype(np.float32)
            inp = np.concatenate([xb, fb], axis=1)
            for W0T, b0, W1T, b1, W2T, b2 in self.mlps:
                h = np.maximum(inp @ W0T + b0, 0.0)
                h = np.maximum(h @ W1T + b1, 0.0)
                m_acc[j:j + len(xb)] += (h @ W2T + b2).ravel()
            if self.resln_mlps:
                for W1T, b1, lw1, lb1, W2T, b2, lw2, lb2, W3T, b3, lw3, lb3, WoT, bo in self.resln_mlps:
                    h = _ln_silu(inp @ W1T + b1, lw1, lb1)
                    h = _ln_silu(h @ W2T + b2, lw2, lb2)
                    h = h + _ln_silu(h @ W3T + b3, lw3, lb3)
                    r_acc[j:j + len(xb)] += (h @ WoT + bo).ravel()
        m = (m_acc / len(self.mlps)) + self.shift_mlp
        if self.resln_mlps and self.w_resln > 0.0:
            r = (r_acc / len(self.resln_mlps)) + self.shift_mlp
            w_m = max(0.0, 1.0 - self.w_lgb - self.w_resln)
            out = self.w_lgb * g + w_m * m + self.w_resln * r
        else:
            out = self.w_lgb * g + (1.0 - self.w_lgb) * m
        return np.clip(out, -30.0, 30.0).astype(np.float32)
