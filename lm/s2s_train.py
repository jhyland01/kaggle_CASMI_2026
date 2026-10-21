"""Colab trainer & evaluator for the downstream Spec2Smiles model (casmi-2026-first-model).

Usage (on the Colab VM):
  python s2s_train.py --plan /content/lm/plan_s2s_v1.json --data /content/ws/s2s_data --lm /content/ws/lm_ckpt/smiles_lm.pt --out /content/results
"""
import argparse
import copy
import hashlib
import json
import math
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, asdict
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from numba import njit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import wasserstein_distance
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DecoderConfig, SmilesDecoder  # noqa: E402
from s2s_prep import featurize_parquet  # noqa: E402

RDLogger.DisableLog("rdApp.*")
if Path("/root/.kaggle/access_token").exists():
    os.environ["KAGGLE_API_TOKEN"] = Path("/root/.kaggle/access_token").read_text().strip()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ==============================================================================
# Configuration (matches casmi-2026-first-model.ipynb Config)
# ==============================================================================
@dataclass
class S2SConfig:
    TESTING: bool = False
    testing_data_fraction: float = 0.30
    val_split_fraction: float = 0.20

    seed: int = 42
    n_mass_bins: int = 10

    ingest_libs: Optional[tuple] = None
    n_auto_libs: int = 0
    min_lib_molecules: int = 3000
    precursor_margin: float = 25.0
    use_test_prec_window: bool = False
    prec_min_da: float = 80.0
    prec_max_da: float = 1200.0
    max_spectra_per_mol: int = 5
    enveda180_cap: int = 2
    non_e180_oversample: int = 2
    filter_to_test_adducts: bool = False
    drop_test_twins: bool = False
    val_group_by: str = "inchikey14"

    batch_size: int = 256
    num_workers: int = 4
    pin_memory: bool = True
    vocab_min_freq: int = 1
    max_smiles_len: int = 160
    max_target_tokens: int = 148

    n_raw_features: int = 8
    drop_feature_cols: tuple = ()
    in_features: int = 8
    robust_clip: float = 100.0
    max_peaks: int = 128
    min_peak_rel_int: float = 0.002
    min_keep_peaks: int = 8
    max_mz: float = 2000.0
    min_wavelength_da: float = 0.004
    n_freqs: int = 64
    n_pair_freqs: int = 16
    n_prec_tokens: int = 4
    use_pairwise_encoder: bool = True

    d_model: int = 640
    nhead: int = 10
    num_encoder_layers: int = 6
    num_decoder_layers: int = 10
    dim_feedforward: int = 2560
    ff_mult: float = 4.0
    decoder_mlp: str = "swiglu"
    decoder_pos: str = "rope"
    dropout: float = 0.05

    epochs: int = 6
    lr: float = 3.5e-4
    betas: tuple = (0.9, 0.95)
    weight_decay: float = 1e-2
    eta_min: float = 1e-6
    label_smoothing: float = 0.0
    use_pretrained_lm: bool = True
    lm_lr_mult: float = 0.05
    gate_lr_mult: float = 1.0
    warmup_ratio: float = 0.05
    freeze_lm_ratio: float = 0.04
    smiles_augment_p: float = 0.0
    n_smiles_variants: int = 0
    max_grad_norm: float = 1.0
    log_interval: int = 100

    num_samples_infer: int = 128
    num_samples_eval: int = 64
    gen_batch_size: int = 16
    sample_temperature: float = 0.8
    sample_top_p: float = 0.90
    max_gen_len: int = 149
    sample_eval_len: int = 80
    max_candidates: int = 25
    n_val_eval_molecules: int = 300
    val_spectra_per_mol: int = 4
    mass_tol_da: float = 0.05
    mass_tiers_da: tuple = (0.0025, 0.010, 0.050)
    lib_weight: float = 0.0

    run_test_inference: bool = True
    init_s2s_dataset: Optional[str] = None
    init_ckpt_path: Optional[str] = None
    interp_ckpt_path: Optional[str] = None
    interp_alpha: float = 0.0
    kaggle_dataset: str = "johnnyhyland/casmi-2026-spec2smiles-model"
    push_kaggle_dataset: bool = True

    # Modular 1-by-1 Experiment Flags (all default False for clean baseline)
    use_multi_temp_schedule: bool = False
    use_continuous_mass_prior: bool = False
    mass_sigma_da: float = 0.0035
    mass_prior_weight: float = 0.35
    best_prob_weight: float = 0.75
    use_teacher_forced_rescoring: bool = False
    tf_rescore_top_k: int = 48
    tf_prob_weight: float = 1.0
    tf_mean_lp_weight: float = 0.15
    use_consensus_decoding: bool = False
    num_consensus_samples: int = 16
    use_fragment_reranker: bool = False
    frag_rerank_weight: float = 0.35
    frag_mz_tol_da: float = 0.012
    use_phys_obs_encoder: bool = False
    use_formula_aux_head: bool = False
    formula_loss_weight: float = 0.08

    def __post_init__(self):
        self.drop_feature_cols = tuple(self.drop_feature_cols)
        self.betas = tuple(self.betas)
        self.mass_tiers_da = tuple(self.mass_tiers_da)
        self.feature_idx = [i for i in range(self.n_raw_features) if i not in self.drop_feature_cols]
        self.in_features = len(self.feature_idx)
        self.max_gen_len = self.max_target_tokens + 1


# ==============================================================================
# Tokenizer, Scaler, Dataset & Precomputed SMILES Variants
# ==============================================================================
def get_smiles_and_key(smi: str) -> Tuple[Optional[str], Optional[str]]:
    if not smi or not isinstance(smi, str):
        return None, None
    smi = smi.strip()
    if not smi:
        return None, None
    try:
        mol = Chem.MolFromSmiles(smi, sanitize=True)
        if mol is None:
            return None, None
        c_smi = Chem.MolToSmiles(mol, canonical=True)
        ik = Chem.MolToInchiKey(mol)
        ik14 = ik[:14] if ik else c_smi
        return c_smi, ik14
    except Exception:
        return None, None


class SmilesTokenizer:
    REGEX_PATTERN = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\%[0-9]{2}|[0-9])"

    def __init__(self, token_to_id: Optional[Dict[str, int]] = None):
        self.regex = re.compile(self.REGEX_PATTERN)
        if token_to_id is None:
            self.special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
            self.token_to_id = {tok: idx for idx, tok in enumerate(self.special_tokens)}
        else:
            self.token_to_id = dict(token_to_id)
        self.id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}
        self.pad_idx = self.token_to_id["<pad>"]
        self.bos_idx = self.token_to_id["<bos>"]
        self.eos_idx = self.token_to_id["<eos>"]
        self.unk_idx = self.token_to_id.get("<unk>", self.pad_idx)

    def __len__(self) -> int:
        return len(self.token_to_id)

    def tokenize(self, smiles_str: str) -> List[str]:
        return self.regex.findall(smiles_str)

    def encode(self, smiles_str: str, max_len: int = 160) -> Tuple[List[int], List[int]]:
        tokens = self.tokenize(smiles_str)
        assert len(tokens) <= max_len - 1
        token_ids = [self.token_to_id.get(t, self.unk_idx) for t in tokens]
        return [self.bos_idx] + token_ids, token_ids + [self.eos_idx]

    def decode(self, token_ids: Union[List[int], torch.Tensor]) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        res = []
        for tid in token_ids:
            if tid in (self.eos_idx, self.pad_idx):
                break
            if tid == self.bos_idx:
                continue
            res.append(self.id_to_token.get(tid, ""))
        return "".join(res)


class RobustFeatureScaler:
    def __init__(self, median: np.ndarray, scale: np.ndarray, clip: float):
        self.median = np.asarray(median, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.clip = float(clip)

    @classmethod
    def fit(cls, X: np.ndarray, clip: float) -> "RobustFeatureScaler":
        X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        med = np.median(X, axis=0)
        q1, q3 = np.percentile(X, [25, 75], axis=0)
        iqr = q3 - q1
        mad = np.median(np.abs(X - med), axis=0) * 1.4826
        std = np.std(X, axis=0)
        scale = np.where(iqr > 1e-3, iqr, np.where(mad > 1e-3, mad, np.where(std > 1e-3, std, 1.0)))
        scale = np.maximum(scale, 1.0)
        return cls(med, scale, clip)

    def transform(self, x: np.ndarray) -> np.ndarray:
        x_clean = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip((x_clean - self.median) / self.scale, -self.clip, self.clip).astype(np.float32)


# ==============================================================================
# Bayesian Collision Energy Posterior Resolver (Model 4: Hierarchical Shrinkage
# Prior + Heteroscedastic Nonlinear Spectral Likelihood + Conjugate Precision Fusion)
# ==============================================================================
M_N2_DA = 28.006148
TOP_CE_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-", "[M+CH2O2-H]-", "[M-H2O+H]+")


@njit
def extract_spectral_observables_numba(
    rows: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    mzs_flat: np.ndarray,
    ints_flat: np.ndarray,
    prec_mzs: np.ndarray,
    neutral_masses: np.ndarray,
    ion_modes: np.ndarray,
    rel_noise_floor: float = 0.002,
) -> np.ndarray:
    n_rows = len(rows)
    out = np.zeros((n_rows, 16), dtype=np.float32)

    for idx in range(n_rows):
        r = rows[idx]
        start = int(offsets[r])
        k = int(lengths[r])
        if k <= 0:
            continue

        prec = max(float(prec_mzs[r]), 1.0)
        nm = max(float(neutral_masses[r]), 1.0)
        core_mz = nm + (1.00727647 if ion_modes[r] > 0.5 else -1.00727647)

        mz_s = mzs_flat[start : start + k]
        it_s = ints_flat[start : start + k]

        imax = 0.0
        for j in range(k):
            if it_s[j] > imax:
                imax = float(it_s[j])
        if imax <= 0.0:
            continue

        thresh = rel_noise_floor * imax
        tic = 0.0
        eff_k = 0
        for j in range(k):
            v = float(it_s[j])
            if v >= thresh:
                tic += v
                eff_k += 1

        if eff_k < 3 or tic <= 0.0:
            thresh = 0.0
            tic = 0.0
            eff_k = 0
            for j in range(k):
                v = float(it_s[j])
                if v > 0.0:
                    tic += v
                    eff_k += 1
        if tic <= 0.0:
            continue

        prec_surv = 0.0
        core_surv = 0.0
        prim_loss = 0.0
        wmz = 0.0
        tic_100 = 0.0
        tic_25 = 0.0
        tic_50 = 0.0
        entropy = 0.0

        for j in range(k):
            v = float(it_s[j])
            if v < thresh or v <= 0.0:
                continue
            p = v / tic
            m = float(mz_s[j])
            ratio = m / prec

            if abs(m - prec) <= 1.5:
                prec_surv += p
            if abs(m - core_mz) <= 1.5:
                core_surv += p
            loss = prec - m
            if 14.0 <= loss <= 60.0:
                prim_loss += p

            wmz += p * ratio
            if m < 100.0:
                tic_100 += p
            if ratio < 0.25:
                tic_25 += p
            if ratio < 0.50:
                tic_50 += p
            entropy -= p * math.log(max(p, 1e-12))

        wvar = 0.0
        for j in range(k):
            v = float(it_s[j])
            if v < thresh or v <= 0.0:
                continue
            p = v / tic
            diff = (float(mz_s[j]) / prec) - wmz
            wvar += p * diff * diff
        wstd = math.sqrt(max(wvar, 0.0))

        q_targets = (0.10, 0.25, 0.50, 0.75, 0.90)
        q_vals = np.zeros(5, dtype=np.float32)
        cum_p = 0.0
        q_idx = 0
        for j in range(k):
            v = float(it_s[j])
            if v < thresh or v <= 0.0:
                continue
            cum_p += v / tic
            r_val = min(float(mz_s[j]) / prec, 1.5)
            while q_idx < 5 and cum_p >= q_targets[q_idx]:
                q_vals[q_idx] = r_val
                q_idx += 1
        while q_idx < 5:
            q_vals[q_idx] = min(wmz, 1.5)
            q_idx += 1

        out[idx, 0] = prec_surv
        out[idx, 1] = core_surv
        out[idx, 2] = prim_loss
        out[idx, 3] = min(wmz, 1.5)
        out[idx, 4] = min(wstd, 1.0)
        out[idx, 5] = q_vals[0]
        out[idx, 6] = q_vals[1]
        out[idx, 7] = q_vals[2]
        out[idx, 8] = q_vals[3]
        out[idx, 9] = q_vals[4]
        out[idx, 10] = tic_100
        out[idx, 11] = tic_25
        out[idx, 12] = tic_50
        out[idx, 13] = entropy
        out[idx, 14] = imax / tic
        out[idx, 15] = math.log1p(eff_k)

    return out


class BayesianCollisionEnergyResolver:
    """
    Two-level Empirical-Bayes Normal-Normal shrinkage prior conditioned on (ion_mode, adduct, precursor_mz bin)
    updated via conjugate precision fusion with a heteroscedastic nonlinear spectral fragmentation likelihood
    (HistGradientBoostingRegressor mean + OOF squared-residual log-variance model over 16 Numba spectral observables).
    """

    def __init__(
        self,
        n_mz_bins: int = 10,
        shrinkage_strength: float = 25.0,
        min_sigma: float = 8.0,
        max_fit_samples: int = 50_000,
        seed: int = 42,
    ):
        self.n_mz_bins = n_mz_bins
        self.shrinkage_strength = shrinkage_strength
        self.min_sigma = min_sigma
        self.max_fit_samples = max_fit_samples
        self.seed = seed
        self.mz_edges_: Optional[np.ndarray] = None
        self.mu_0_: float = 36.84
        self.sigma_0_: float = 19.79
        self.mode_adduct_stats_: Dict[Tuple[int, str], Tuple[float, float]] = {}
        self.cell_stats_: Dict[Tuple[int, str, int], Tuple[float, float]] = {}
        self.gbdt_mean_: Optional[HistGradientBoostingRegressor] = None
        self.gbdt_logvar_: Optional[HistGradientBoostingRegressor] = None
        self.cal_scale_: float = 1.0

    def _assign_mz_bin(self, prec_mz: np.ndarray) -> np.ndarray:
        return np.clip(np.digitize(prec_mz, self.mz_edges_[1:-1]), 0, self.n_mz_bins - 1)

    @staticmethod
    def _build_design_matrix(
        prec: np.ndarray,
        nm: np.ndarray,
        is_pos: np.ndarray,
        adduct_s: np.ndarray,
        spec_mat: np.ndarray,
    ) -> np.ndarray:
        prec_c = np.clip(prec.astype(np.float64), 50.0, 2000.0)
        nm_c = np.clip(nm.astype(np.float64), 50.0, 2000.0)
        log_prec = np.log(prec_c)
        com_factor = M_N2_DA / (M_N2_DA + prec_c)
        pos_f = (is_pos > 0.5).astype(np.float64)
        spec_f = spec_mat.astype(np.float64)

        inter_wmz = log_prec * spec_f[:, 3]
        inter_surv = log_prec * spec_f[:, 0]
        inter_ent = log_prec * spec_f[:, 13]
        inter_lt25 = log_prec * spec_f[:, 11]
        adduct_ohe = np.column_stack([(adduct_s == a).astype(np.float64) for a in TOP_CE_ADDUCTS])

        X = np.column_stack([
            prec_c / 500.0,
            log_prec,
            nm_c / 500.0,
            com_factor,
            pos_f,
            spec_f,
            inter_wmz,
            inter_surv,
            inter_ent,
            inter_lt25,
            adduct_ohe,
        ])
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def _predict_prior(self, is_pos: np.ndarray, adduct_s: np.ndarray, prec_mz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mz_bins = self._assign_mz_bin(prec_mz)
        modes = (is_pos > 0.5).astype(np.int32)
        n = len(prec_mz)
        mu_p = np.empty(n, dtype=np.float64)
        sd_p = np.empty(n, dtype=np.float64)
        for i, (m, a, b) in enumerate(zip(modes, adduct_s, mz_bins)):
            key_c = (int(m), str(a), int(b))
            if key_c in self.cell_stats_:
                mu_p[i], sd_p[i] = self.cell_stats_[key_c]
            elif (int(m), str(a)) in self.mode_adduct_stats_:
                mu_p[i], sd_p[i] = self.mode_adduct_stats_[(int(m), str(a))]
            else:
                mu_p[i], sd_p[i] = self.mu_0_, self.sigma_0_
        return mu_p, sd_p

    @staticmethod
    def _conjugate_update(
        mu_prior: np.ndarray,
        sd_prior: np.ndarray,
        mu_lik: np.ndarray,
        sd_lik: np.ndarray,
        min_ce: float = 2.0,
        max_ce: float = 180.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        prec_prior = 1.0 / np.maximum(sd_prior ** 2, 1e-4)
        prec_lik = 1.0 / np.maximum(sd_lik ** 2, 1e-4)
        prec_post = prec_prior + prec_lik
        var_post = 1.0 / prec_post
        mu_post = var_post * (prec_prior * mu_prior + prec_lik * mu_lik)
        return np.clip(mu_post, min_ce, max_ce), np.sqrt(var_post)

    def fit(
        self,
        train_rows: np.ndarray,
        features_mmap: np.ndarray,
        offsets: np.ndarray,
        lengths: np.ndarray,
        mzs_flat: np.ndarray,
        ints_flat: np.ndarray,
        adduct_arr: np.ndarray,
        key_arr: np.ndarray,
    ) -> "BayesianCollisionEnergyResolver":
        t0 = time.time()
        train_rows = np.asarray(train_rows, dtype=np.int64)
        ion_all = np.asarray(features_mmap[:, 0], dtype=np.float32)
        prec_all = np.asarray(features_mmap[:, 1], dtype=np.float32)
        ce_all = np.asarray(features_mmap[:, 2], dtype=np.float32)
        nm_all = np.asarray(features_mmap[:, 7], dtype=np.float32)
        len_all = np.asarray(lengths, dtype=np.int64)

        ce_tr = ce_all[train_rows]
        prec_tr = prec_all[train_rows]
        len_tr = len_all[train_rows]
        obs_mask = (
            np.isfinite(ce_tr)
            & (ce_tr > 0.5)
            & (ce_tr <= 200.0)
            & (len_tr >= 3)
            & (prec_tr >= 80.0)
            & (prec_tr <= 1200.0)
        )
        obs_rows = train_rows[obs_mask]
        y_obs = ce_all[obs_rows].astype(np.float64)
        prec_obs = prec_all[obs_rows].astype(np.float64)
        modes_obs = (ion_all[obs_rows] > 0.5).astype(np.int32)
        adducts_obs = adduct_arr[obs_rows].astype(str)

        self.mu_0_ = float(np.mean(y_obs))
        self.sigma_0_ = float(max(np.std(y_obs), self.min_sigma))
        self.mz_edges_ = np.quantile(prec_obs, np.linspace(0.0, 1.0, self.n_mz_bins + 1))
        mz_bins_obs = self._assign_mz_bin(prec_obs)

        tmp_df = pd.DataFrame({"y": y_obs, "mode": modes_obs, "adduct": adducts_obs, "mz_bin": mz_bins_obs})
        for (m, a), grp in tmp_df.groupby(["mode", "adduct"]):
            n_g = len(grp)
            w = n_g / (n_g + self.shrinkage_strength)
            mu_ma = w * float(grp["y"].mean()) + (1.0 - w) * self.mu_0_
            sd_raw = float(grp["y"].std()) if n_g > 5 else self.sigma_0_
            sd_ma = max(w * sd_raw + (1.0 - w) * self.sigma_0_, self.min_sigma)
            self.mode_adduct_stats_[(int(m), str(a))] = (mu_ma, sd_ma)

        for (m, a, b), grp in tmp_df.groupby(["mode", "adduct", "mz_bin"]):
            n_c = len(grp)
            mu_p, sd_p = self.mode_adduct_stats_.get((int(m), str(a)), (self.mu_0_, self.sigma_0_))
            w = n_c / (n_c + self.shrinkage_strength)
            mu_c = w * float(grp["y"].mean()) + (1.0 - w) * mu_p
            sd_raw = float(grp["y"].std()) if n_c > 5 else sd_p
            sd_c = max(w * sd_raw + (1.0 - w) * sd_p, self.min_sigma)
            self.cell_stats_[(int(m), str(a), int(b))] = (mu_c, sd_c)

        rng = np.random.default_rng(self.seed)
        if len(obs_rows) > self.max_fit_samples:
            fit_obs_rows = np.sort(rng.choice(obs_rows, size=self.max_fit_samples, replace=False))
        else:
            fit_obs_rows = obs_rows

        spec_fit = extract_spectral_observables_numba(
            fit_obs_rows, offsets, lengths, mzs_flat, ints_flat, prec_all, nm_all, ion_all
        )
        X_fit = self._build_design_matrix(
            prec_all[fit_obs_rows],
            nm_all[fit_obs_rows],
            ion_all[fit_obs_rows],
            adduct_arr[fit_obs_rows].astype(str),
            spec_fit,
        )
        y_fit = ce_all[fit_obs_rows].astype(np.float64)
        groups_fit = pd.Series(key_arr[fit_obs_rows]).fillna("unk").astype(str).to_numpy()

        gkf = GroupKFold(n_splits=3)
        oof_mu = np.zeros(len(fit_obs_rows), dtype=np.float64)
        for tr_i, va_i in gkf.split(X_fit, y_fit, groups=groups_fit):
            m_fold = HistGradientBoostingRegressor(
                loss="squared_error", max_iter=200, learning_rate=0.06, max_leaf_nodes=63,
                min_samples_leaf=50, l2_regularization=1.0, random_state=self.seed,
            )
            m_fold.fit(X_fit[tr_i], y_fit[tr_i])
            oof_mu[va_i] = m_fold.predict(X_fit[va_i])

        self.gbdt_mean_ = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=250, learning_rate=0.06, max_leaf_nodes=63,
            min_samples_leaf=50, l2_regularization=1.0, random_state=self.seed,
        ).fit(X_fit, y_fit)

        oof_log_var = np.log(np.clip((y_fit - oof_mu) ** 2, 4.0, 2500.0))
        self.gbdt_logvar_ = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=150, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=100, l2_regularization=2.0, random_state=self.seed,
        ).fit(X_fit, oof_log_var)

        oof_mu_p, oof_sd_p = self._predict_prior(
            ion_all[fit_obs_rows], adduct_arr[fit_obs_rows].astype(str), prec_all[fit_obs_rows].astype(np.float64)
        )
        oof_sd_lik = np.exp(0.5 * self.gbdt_logvar_.predict(X_fit)) * 1.25
        oof_mu_post, oof_sd_post_raw = self._conjugate_update(oof_mu_p, oof_sd_p, oof_mu, oof_sd_lik)
        self.cal_scale_ = float(np.percentile(np.abs(y_fit - oof_mu_post) / np.maximum(oof_sd_post_raw, 1e-3), 68.27))
        oof_mae = float(np.mean(np.abs(y_fit - oof_mu_post)))
        log(
            f"[BayesianCE] fitted prior N({self.mu_0_:.1f}, {self.sigma_0_:.1f}^2) on {len(obs_rows):,} rows "
            f"& heteroscedastic spectral likelihood on {len(fit_obs_rows):,} rows in {time.time() - t0:.1f}s "
            f"(OOF posterior MAE={oof_mae:.2f} eV, cal_scale={self.cal_scale_:.3f})"
        )
        return self

    def resolve(
        self,
        features_mmap: np.ndarray,
        offsets: np.ndarray,
        lengths: np.ndarray,
        mzs_flat: np.ndarray,
        ints_flat: np.ndarray,
        adduct_arr: np.ndarray,
        split_label: str = "train",
        only_rows: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        t0 = time.time()
        ce_resolved = np.asarray(features_mmap[:, 2], dtype=np.float32).copy()
        if only_rows is not None:
            cand_rows = np.unique(np.asarray(only_rows, dtype=np.int64))
            ce_cand = ce_resolved[cand_rows]
            bad_rows = cand_rows[np.isnan(ce_cand) | (ce_cand <= 0.5) | (ce_cand > 200.0)]
            total_checked = len(cand_rows)
        else:
            bad_rows = np.flatnonzero(np.isnan(ce_resolved) | (ce_resolved <= 0.5) | (ce_resolved > 200.0))
            total_checked = len(ce_resolved)
        if len(bad_rows) == 0:
            log(f"[BayesianCE] {split_label}: 0 / {total_checked:,} rows needed posterior resolution (100% valid observed CE)")
            return ce_resolved

        ion_all = np.asarray(features_mmap[:, 0], dtype=np.float32)
        prec_all = np.asarray(features_mmap[:, 1], dtype=np.float32)
        nm_all = np.asarray(features_mmap[:, 7], dtype=np.float32)
        adduct_bad = adduct_arr[bad_rows].astype(str)

        mu_p, sd_p = self._predict_prior(ion_all[bad_rows], adduct_bad, prec_all[bad_rows].astype(np.float64))
        spec_bad = extract_spectral_observables_numba(
            bad_rows, offsets, lengths, mzs_flat, ints_flat, prec_all, nm_all, ion_all
        )
        X_bad = self._build_design_matrix(
            prec_all[bad_rows], nm_all[bad_rows], ion_all[bad_rows], adduct_bad, spec_bad
        )
        mu_lik = self.gbdt_mean_.predict(X_bad)
        sd_lik = np.exp(0.5 * self.gbdt_logvar_.predict(X_bad)) * 1.25
        empty_spec = np.asarray(lengths[bad_rows]) <= 0
        if np.any(empty_spec):
            sd_lik[empty_spec] = 1e6

        mu_post, sd_post_raw = self._conjugate_update(mu_p, sd_p, mu_lik, sd_lik)
        ce_resolved[bad_rows] = mu_post.astype(np.float32)
        log(
            f"[BayesianCE] {split_label}: resolved {len(bad_rows):,} / {total_checked:,} missing/anomalous CE rows "
            f"({100.0 * len(bad_rows) / max(total_checked, 1):.2f}%) in {time.time() - t0:.1f}s -> "
            f"posterior mean={float(np.mean(mu_post)):.1f} eV, IQR=[{float(np.percentile(mu_post, 25)):.1f}, {float(np.percentile(mu_post, 75)):.1f}] eV"
        )
        return ce_resolved


_WORKER_TOK = None
_WORKER_MAX_TOK = 100
_WORKER_N_VAR = 16


def _init_var_worker(token_to_id, max_target_tokens, n_variants):
    global _WORKER_TOK, _WORKER_MAX_TOK, _WORKER_N_VAR
    _WORKER_TOK = SmilesTokenizer(token_to_id)
    _WORKER_MAX_TOK = max_target_tokens
    _WORKER_N_VAR = n_variants


def _build_smi_variants(smi: str) -> Tuple[str, List[List[int]]]:
    """Returns (smi, list_of_token_id_lists) where index 0 is canonical and 1..K are valid random SMILES."""
    tok = _WORKER_TOK
    c_ids = [tok.token_to_id.get(t, tok.unk_idx) for t in tok.tokenize(smi)]
    out = [c_ids]
    if _WORKER_N_VAR > 0:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                seed = int(hashlib.md5(smi.encode()).hexdigest()[:7], 16) + 1
                for r in Chem.MolToRandomSmilesVect(mol, _WORKER_N_VAR, randomSeed=seed):
                    rtoks = tok.tokenize(r)
                    if len(rtoks) <= _WORKER_MAX_TOK and all(t in tok.token_to_id for t in rtoks):
                        out.append([tok.token_to_id[t] for t in rtoks])
        except Exception:
            pass
    return smi, out


class MassSpecDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        offsets: np.ndarray,
        lengths: np.ndarray,
        mzs: np.ndarray,
        ints: np.ndarray,
        smiles_arr: Optional[np.ndarray] = None,
        indices: Optional[np.ndarray] = None,
        max_peaks: int = 128,
        min_peak_rel_int: float = 0.002,
        min_keep_peaks: int = 8,
        feature_idx: Optional[List[int]] = None,
        scaler: Optional[RobustFeatureScaler] = None,
        smi_variants: Optional[Dict[str, List[List[int]]]] = None,
        augment_p: float = 0.0,
        bos_idx: int = 1,
        eos_idx: int = 2,
        ce_override: Optional[np.ndarray] = None,
    ):
        self.features = features
        self.offsets = offsets
        self.lengths = lengths
        self.mzs = mzs
        self.ints = ints
        self.smiles_arr = smiles_arr
        self.indices = indices
        self.max_peaks = max_peaks
        self.min_peak_rel_int = float(min_peak_rel_int)
        self.min_keep_peaks = int(min_keep_peaks)
        self.feature_idx = feature_idx
        self.scaler = scaler
        self.smi_variants = smi_variants
        self.augment_p = augment_p
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.ce_override = ce_override

    def __len__(self) -> int:
        return len(self.indices) if self.indices is not None else len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        actual_idx = int(self.indices[idx]) if self.indices is not None else idx
        raw_f = np.nan_to_num(np.asarray(self.features[actual_idx], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if self.ce_override is not None:
            raw_f[2] = float(self.ce_override[actual_idx])
        feat = raw_f[self.feature_idx]
        if self.scaler is not None:
            feat = self.scaler.transform(feat)

        start = int(self.offsets[actual_idx])
        k = int(self.lengths[actual_idx])
        mz_slice = self.mzs[start:start + k].copy()
        int_slice = self.ints[start:start + k].copy()

        if k > 0:
            imax = float(int_slice.max())
            if imax > 0.0:
                int_slice = int_slice / imax
            if self.min_peak_rel_int > 0.0 and k > self.min_keep_peaks:
                keep_mask = int_slice >= self.min_peak_rel_int
                if int(keep_mask.sum()) >= self.min_keep_peaks:
                    mz_slice = mz_slice[keep_mask]
                    int_slice = int_slice[keep_mask]
                    k = len(mz_slice)
                else:
                    top_idx = np.argpartition(-int_slice, self.min_keep_peaks)[:self.min_keep_peaks]
                    top_idx = top_idx[np.argsort(mz_slice[top_idx])]
                    mz_slice = mz_slice[top_idx]
                    int_slice = int_slice[top_idx]
                    k = len(mz_slice)

        if self.max_peaks is not None and k > self.max_peaks:
            top_idx = np.argpartition(-int_slice, self.max_peaks)[:self.max_peaks]
            top_idx = top_idx[np.argsort(mz_slice[top_idx])]
            mz_slice = mz_slice[top_idx]
            int_slice = int_slice[top_idx]
            k = self.max_peaks

        item: Dict[str, Any] = {
            "features": torch.from_numpy(feat),
            "mzs": torch.from_numpy(mz_slice),
            "intensities": torch.from_numpy(int_slice),
            "length": k,
        }
        if self.smiles_arr is not None and self.smi_variants is not None:
            smi = self.smiles_arr[actual_idx]
            vars_list = self.smi_variants[smi]
            if self.augment_p > 0.0 and len(vars_list) > 1 and random.random() < self.augment_p:
                ids = vars_list[random.randint(1, len(vars_list) - 1)]
            else:
                ids = vars_list[0]
            item["dec_in"] = [self.bos_idx] + ids
            item["tgt"] = ids + [self.eos_idx]
            item["smiles"] = smi
        return item


def collate_spectral_batch(batch: List[Dict[str, Any]], pad_idx: int = 0) -> Dict[str, Any]:
    batch_size = len(batch)
    features = torch.stack([item["features"] for item in batch])
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)
    max_peak_len = max(int(lengths.max().item()), 1)

    mzs_padded = torch.zeros(batch_size, max_peak_len, dtype=torch.float32)
    ints_padded = torch.zeros(batch_size, max_peak_len, dtype=torch.float32)
    for i, item in enumerate(batch):
        k = item["length"]
        if k > 0:
            mzs_padded[i, :k] = item["mzs"]
            ints_padded[i, :k] = item["intensities"]

    out: Dict[str, Any] = {
        "features": features,
        "mzs": mzs_padded,
        "intensities": ints_padded,
        "lengths": lengths,
    }
    if "dec_in" in batch[0]:
        max_tok = max(len(item["dec_in"]) for item in batch)
        padded_dec = torch.full((batch_size, max_tok), pad_idx, dtype=torch.long)
        padded_tgt = torch.full((batch_size, max_tok), pad_idx, dtype=torch.long)
        for i, item in enumerate(batch):
            L = len(item["dec_in"])
            padded_dec[i, :L] = torch.tensor(item["dec_in"], dtype=torch.long)
            padded_tgt[i, :L] = torch.tensor(item["tgt"], dtype=torch.long)
        out["decoder_input_ids"] = padded_dec
        out["target_ids"] = padded_tgt
        out["targets"] = {"normalized_smiles": [item["smiles"] for item in batch]}
    return out


# ==============================================================================
# Spec2Smiles Model (Sub-Dalton Harmonics + Pairwise Mass-Difference Encoder)
# ==============================================================================
CHEM_WAVELENGTHS_DA = (
    1.00335484,   # 13C - 12C isotope step
    1.00782503,   # H
    2.01565006,   # H2 (DBE unsaturation step)
    14.01565006,  # CH2 (homologous series step)
    15.99491462,  # O
    17.02654910,  # NH3
    18.01056468,  # H2O
    27.99491462,  # CO
    28.03130013,  # C2H4
    43.98982924,  # CO2
)


class PairwiseEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.drop2 = nn.Dropout(dropout)
        self.drop_ff = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(B, S, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias.to(q.dtype),
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        x = x + self.drop1(self.out_proj(y.transpose(1, 2).reshape(B, S, D)))

        h2 = self.norm2(x)
        ff = self.linear2(self.drop_ff(F.gelu(self.linear1(h2))))
        if ff.dtype == torch.float16:
            ff = ff.float().clamp(-3e4, 3e4).to(h2.dtype)
        x = x + self.drop2(ff)
        return x


class SpectralSmilesTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        cfg: S2SConfig,
        pad_idx: int = 0,
        bos_idx: int = 1,
        eos_idx: int = 2,
    ):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.nhead = cfg.nhead
        self.num_encoder_layers = cfg.num_encoder_layers
        self.pad_idx = pad_idx
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.max_smiles_len = cfg.max_smiles_len
        self.max_mz = cfg.max_mz
        self.n_prec_tokens = getattr(cfg, "n_prec_tokens", 4)
        self.n_pair_freqs = int(getattr(cfg, "n_pair_freqs", 16))
        self.use_pairwise_encoder = bool(getattr(cfg, "use_pairwise_encoder", True))

        self.register_buffer("feat_median", torch.zeros(cfg.in_features, dtype=torch.float32))
        self.register_buffer("feat_scale", torch.ones(cfg.in_features, dtype=torch.float32))

        # 1. Full log-spaced coarse-to-1Da bands across [1.0, max_mz] Da
        freq_bands = 2.0 ** torch.linspace(0, math.log2(cfg.max_mz), cfg.n_freqs)
        self.register_buffer("freq_bands", freq_bands)

        # 2. Exact chemical neutral-loss / homologous series wavelengths
        chem_wl = torch.tensor(CHEM_WAVELENGTHS_DA, dtype=torch.float32)
        self.register_buffer("chem_wavelengths", chem_wl)
        self.register_buffer("chem_inv_wl", (2.0 * math.pi) / chem_wl)

        self.fourier_dim = 2 * cfg.n_freqs + 2 * len(CHEM_WAVELENGTHS_DA) + 3

        prec_in_dim = cfg.in_features + 6 + 8 + 2 * self.fourier_dim
        self.precursor_proj = nn.Sequential(
            nn.Linear(prec_in_dim, cfg.d_model * 2),
            nn.GELU(),
            nn.Linear(cfg.d_model * 2, cfg.d_model * self.n_prec_tokens),
            nn.LayerNorm(cfg.d_model * self.n_prec_tokens),
        )
        peak_in_dim = 3 * self.fourier_dim + 7
        self.peak_proj = nn.Sequential(
            nn.Linear(peak_in_dim, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
        )

        pair_log_wl = torch.exp(torch.linspace(math.log(500.0), math.log(1.0), self.n_pair_freqs))
        pair_wl = torch.cat([pair_log_wl, chem_wl], dim=0)
        self.register_buffer("pair_wavelengths", pair_wl)
        self.register_buffer("pair_inv_wavelengths", (2.0 * math.pi) / pair_wl)
        self.pair_in_dim = 2 * len(pair_wl) + 3
        self.pair_proj = nn.Sequential(
            nn.Linear(self.pair_in_dim, 32),
            nn.GELU(),
            nn.Linear(32, cfg.nhead),
        )
        # Zero-init residual scales on pairwise mass-difference & intensity bias for clean early gradients
        self.layer_pair_scale = nn.Parameter(torch.zeros(cfg.num_encoder_layers, cfg.nhead, 1, 1))
        self.int_key_scale = nn.Parameter(torch.zeros(cfg.num_encoder_layers, cfg.nhead, 1, 1))

        self.encoder_layers = nn.ModuleList([
            PairwiseEncoderLayer(
                d_model=cfg.d_model,
                nhead=cfg.nhead,
                dim_feedforward=cfg.dim_feedforward,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.num_encoder_layers)
        ])
        self.encoder_norm = nn.LayerNorm(cfg.d_model)

        for mod in (self.precursor_proj, self.peak_proj, self.encoder_layers):
            for name, p in mod.named_parameters():
                if p.dim() > 1:
                    if "out_proj.weight" in name or "linear2.weight" in name:
                        nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.num_encoder_layers))
                    else:
                        nn.init.normal_(p, std=0.02)
                elif "bias" in name:
                    nn.init.zeros_(p)
        nn.init.normal_(self.pair_proj[0].weight, std=0.02)
        nn.init.zeros_(self.pair_proj[0].bias)
        nn.init.normal_(self.pair_proj[2].weight, std=0.01)
        nn.init.zeros_(self.pair_proj[2].bias)

        self.dec_cfg = DecoderConfig(
            vocab_size=vocab_size,
            d_model=cfg.d_model,
            n_layers=cfg.num_decoder_layers,
            n_heads=cfg.nhead,
            ff_mult=cfg.ff_mult,
            mlp=cfg.decoder_mlp,
            pos=cfg.decoder_pos,
            dropout=cfg.dropout,
            max_len=cfg.max_smiles_len,
            pad_id=pad_idx,
            cross_attention=True,
        )
        self.smiles_decoder = SmilesDecoder(self.dec_cfg)

        self.use_phys_obs_encoder = bool(getattr(cfg, "use_phys_obs_encoder", False))
        if self.use_phys_obs_encoder:
            self.phys_regime_proj = nn.Sequential(
                nn.Linear(14, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model * self.n_prec_tokens),
            )
            nn.init.normal_(self.phys_regime_proj[0].weight, std=0.02)
            nn.init.zeros_(self.phys_regime_proj[0].bias)
            nn.init.zeros_(self.phys_regime_proj[2].weight)
            nn.init.zeros_(self.phys_regime_proj[2].bias)

        self.use_formula_aux_head = bool(getattr(cfg, "use_formula_aux_head", False))
        if self.use_formula_aux_head:
            self.formula_head = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_model // 2),
                nn.GELU(),
                nn.Linear(cfg.d_model // 2, 12),
            )
            nn.init.normal_(self.formula_head[0].weight, std=0.02)
            nn.init.zeros_(self.formula_head[0].bias)
            nn.init.normal_(self.formula_head[2].weight, std=0.01)
            nn.init.zeros_(self.formula_head[2].bias)

    def _fourier(self, mass_tensor: torch.Tensor) -> torch.Tensor:
        m = mass_tensor.float()
        angles = m.unsqueeze(-1) * self.freq_bands.view(1, 1, -1) * (2.0 * math.pi / self.max_mz)
        coarse_sc = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

        chem_phase = torch.remainder(m.unsqueeze(-1), self.chem_wavelengths.view(1, 1, -1)) * self.chem_inv_wl.view(1, 1, -1)
        chem_sc = 0.5 * torch.cat([torch.sin(chem_phase), torch.cos(chem_phase)], dim=-1)

        md = m - torch.round(m)
        m_k = m * (14.00000000 / 14.01565006)
        kmd_ch2 = m_k - torch.round(m_k)
        m_h = m * (1.00000000 / 1.00782503)
        kmd_h = m_h - torch.round(m_h)
        defects = torch.stack([md, kmd_ch2, kmd_h], dim=-1)
        return torch.cat([coarse_sc, chem_sc, defects], dim=-1)

    def encode(
        self, features: torch.Tensor, mzs: torch.Tensor, ints: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K = mzs.shape
        idx_range = torch.arange(K, device=mzs.device).unsqueeze(0)
        peak_padding = idx_range >= lengths.unsqueeze(1)
        prec_padding = torch.zeros(B, self.n_prec_tokens, dtype=torch.bool, device=mzs.device)
        src_key_padding_mask = torch.cat([prec_padding, peak_padding], dim=1)
        valid_peak = (~peak_padding).float()

        with torch.amp.autocast("cuda", enabled=False):
            raw_feats = features.float() * self.feat_scale.view(1, -1) + self.feat_median.view(1, -1)
            if raw_feats.shape[1] >= 8:
                ion_mode = raw_feats[:, 0:1]
                prec_mz = torch.clamp(raw_feats[:, 1:2], min=0.0, max=self.max_mz)
                ce_ev = torch.clamp(raw_feats[:, 2:3], min=0.0, max=300.0)
                adduct_delta = torch.clamp(raw_feats[:, 6:7], min=-100.0, max=200.0)
                neutral_mass = torch.clamp(raw_feats[:, 7:8], min=0.0, max=self.max_mz)
            else:
                ion_mode = raw_feats[:, 0:1]
                prec_mz = torch.clamp(raw_feats[:, 1:2], min=0.0, max=self.max_mz)
                ce_ev = torch.zeros_like(prec_mz)
                adduct_delta = torch.clamp(raw_feats[:, 5:6], min=-100.0, max=200.0)
                neutral_mass = torch.clamp(raw_feats[:, 6:7], min=0.0, max=self.max_mz)

            proton_shift = torch.where(ion_mode > 0.5, 1.00727647, -1.00727647)
            core_ion_mz = torch.clamp(neutral_mass + proton_shift, min=0.0, max=self.max_mz)

            nm_md = neutral_mass - torch.round(neutral_mass)
            md_harm_angles = nm_md * (2.0 * math.pi) * torch.tensor([1.0, 2.0, 4.0, 8.0], device=mzs.device).view(1, 4)
            nm_md_harmonics = 0.5 * torch.cat([torch.sin(md_harm_angles), torch.cos(md_harm_angles)], dim=-1)

            phys_extra = torch.cat([
                ce_ev / 60.0,
                (ce_ev > 0.0).float(),
                adduct_delta / 25.0,
                (adduct_delta >= 0.0).float(),
                (core_ion_mz - prec_mz) / 25.0,
                nm_md * 2.0,
            ], dim=-1)

            prec_fourier = torch.cat([self._fourier(prec_mz), self._fourier(neutral_mass)], dim=-1).squeeze(1)
            prec_in = torch.cat([features.float(), phys_extra, nm_md_harmonics, prec_fourier], dim=-1)
            prec_tokens = self.precursor_proj(prec_in).view(B, self.n_prec_tokens, self.d_model)

            mzs_f = mzs.float()
            loss_from_prec = torch.clamp(prec_mz - mzs_f, min=0.0, max=self.max_mz)
            loss_from_core = torch.clamp(core_ion_mz - mzs_f, min=0.0, max=self.max_mz)

            c_ints = torch.clamp(ints.float(), min=0.0) * valid_peak
            int_sum = c_ints.sum(dim=1, keepdim=True).clamp(min=1e-6)
            int_share_2d = c_ints / int_sum
            int_share = int_share_2d.unsqueeze(-1)
            c_ints_u = c_ints.unsqueeze(-1)

            if self.use_phys_obs_encoder:
                prec_safe = prec_mz.clamp(min=80.0)
                nm_safe = neutral_mass.clamp(min=80.0)
                nce = (ce_ev * 500.0 / prec_safe) / 60.0
                e_com = (ce_ev * (M_N2_DA / (M_N2_DA + prec_safe))) / 10.0
                dof = (3.0 * (nm_safe / 14.0) - 6.0).clamp(min=6.0)
                e_dof = (ce_ev * (M_N2_DA / (M_N2_DA + prec_safe))) / dof * 10.0

                surv_prec = (int_share_2d * (torch.abs(mzs_f - prec_mz) <= 1.5).float() * valid_peak).sum(dim=1, keepdim=True)
                surv_core = (int_share_2d * (torch.abs(mzs_f - core_ion_mz) <= 1.5).float() * valid_peak).sum(dim=1, keepdim=True)
                low_frac = (int_share_2d * (mzs_f < 0.35 * prec_safe).float() * valid_peak).sum(dim=1, keepdim=True)
                mid_frac = (int_share_2d * ((mzs_f >= 0.35 * prec_safe) & (mzs_f < 0.75 * prec_safe)).float() * valid_peak).sum(dim=1, keepdim=True)

                norm_mz = (mzs_f / prec_safe).clamp(min=0.0, max=1.5)
                mean_nmz = (int_share_2d * norm_mz).sum(dim=1, keepdim=True)
                var_nmz = (int_share_2d * ((norm_mz - mean_nmz) ** 2) * valid_peak).sum(dim=1, keepdim=True)
                std_nmz = torch.sqrt(var_nmz.clamp(min=1e-6))

                p_safe = int_share_2d.clamp(min=1e-7)
                ent = -(int_share_2d * torch.log(p_safe) * valid_peak).sum(dim=1, keepdim=True)
                norm_ent = ent / torch.log(lengths.float().unsqueeze(1).clamp(min=2.0))

                loss_h2o = (int_share_2d * ((torch.abs(loss_from_prec - 18.0106) <= 0.05) | (torch.abs(loss_from_core - 18.0106) <= 0.05)).float() * valid_peak).sum(dim=1, keepdim=True)
                loss_co = (int_share_2d * ((torch.abs(loss_from_prec - 27.9949) <= 0.05) | (torch.abs(loss_from_core - 27.9949) <= 0.05)).float() * valid_peak).sum(dim=1, keepdim=True)
                loss_co2 = (int_share_2d * ((torch.abs(loss_from_prec - 43.9898) <= 0.05) | (torch.abs(loss_from_core - 43.9898) <= 0.05)).float() * valid_peak).sum(dim=1, keepdim=True)
                loss_nh3 = (int_share_2d * ((torch.abs(loss_from_prec - 17.0265) <= 0.05) | (torch.abs(loss_from_core - 17.0265) <= 0.05)).float() * valid_peak).sum(dim=1, keepdim=True)

                phys_regime = torch.cat([
                    nce, e_com, e_dof, surv_prec, surv_core, low_frac, mid_frac,
                    mean_nmz, std_nmz, norm_ent, loss_h2o, loss_co, loss_co2, loss_nh3,
                ], dim=-1)
                prec_tokens = prec_tokens + self.phys_regime_proj(phys_regime).view(B, self.n_prec_tokens, self.d_model)

            diff_kk = mzs_f.unsqueeze(2) - mzs_f.unsqueeze(1)
            valid_kk = valid_peak.unsqueeze(2) * valid_peak.unsqueeze(1)
            int_ratio_ji = (c_ints.unsqueeze(1) / (c_ints.unsqueeze(2) + 1e-4)).clamp(max=10.0)

            c13_match = torch.exp(-0.5 * ((diff_kk - 1.00335484) / 0.0045) ** 2) * valid_kk
            is_c13_peak = torch.tanh((c13_match * (c_ints.unsqueeze(1) > c_ints.unsqueeze(2)).float() * int_ratio_ji).sum(dim=2, keepdim=True))
            c13_daughter = torch.clamp((c13_match.transpose(1, 2) * int_ratio_ji).sum(dim=2, keepdim=True), min=0.0, max=1.5)

            m2_match = torch.exp(-0.5 * ((diff_kk - 1.99705) / 0.0065) ** 2) * valid_kk
            m2_daughter = torch.clamp((m2_match.transpose(1, 2) * int_ratio_ji).sum(dim=2, keepdim=True), min=0.0, max=2.0)

            peak_int_feats = torch.cat([
                torch.sqrt(c_ints_u),
                torch.log1p(c_ints_u * 1000.0) / 7.0,
                c_ints_u,
                int_share,
                0.5 * is_c13_peak,
                0.5 * c13_daughter,
                0.5 * m2_daughter,
            ], dim=-1)

            peak_in = torch.cat([
                self._fourier(mzs_f),
                self._fourier(loss_from_prec),
                0.5 * self._fourier(loss_from_core),
                peak_int_feats,
            ], dim=-1)
            peak_tokens = self.peak_proj(peak_in) + prec_tokens[:, :1, :]
            enc_tokens = torch.cat([prec_tokens, peak_tokens], dim=1)

            S = self.n_prec_tokens + K
            if self.use_pairwise_encoder:
                prec_ref_mzs = torch.cat([prec_mz, core_ion_mz, neutral_mass, prec_mz], dim=1)[:, :self.n_prec_tokens]
                all_mzs = torch.cat([prec_ref_mzs, mzs_f], dim=1)
                dm = torch.abs(all_mzs.unsqueeze(2) - all_mzs.unsqueeze(1))
                pair_phase = (
                    torch.remainder(dm.unsqueeze(-1), self.pair_wavelengths.view(1, 1, 1, -1))
                    * self.pair_inv_wavelengths.view(1, 1, 1, -1)
                )
                dm_md = dm - torch.round(dm)
                dm_k = dm * (14.00000000 / 14.01565006)
                dm_kmd = dm_k - torch.round(dm_k)
                pair_in = torch.cat([
                    torch.sin(pair_phase),
                    torch.cos(pair_phase),
                    (dm / self.max_mz).unsqueeze(-1),
                    dm_md.unsqueeze(-1),
                    dm_kmd.unsqueeze(-1),
                ], dim=-1)
                base_pair_bias = 4.0 * torch.tanh(self.pair_proj(pair_in)).permute(0, 3, 1, 2).contiguous()
            else:
                base_pair_bias = torch.zeros(B, self.nhead, S, S, dtype=torch.float32, device=mzs.device)

            key_log_int = torch.cat([
                torch.zeros(B, self.n_prec_tokens, dtype=torch.float32, device=mzs.device),
                torch.log(c_ints.clamp(min=1e-4)),
            ], dim=1)
            pad_bias = torch.zeros(B, 1, 1, S, dtype=torch.float32, device=mzs.device).masked_fill(
                src_key_padding_mask.view(B, 1, 1, S), -1e4
            )

            x = enc_tokens
            for l_idx, layer in enumerate(self.encoder_layers):
                layer_bias = (
                    self.layer_pair_scale[l_idx] * base_pair_bias
                    + self.int_key_scale[l_idx] * key_log_int.view(B, 1, 1, S)
                    + pad_bias
                )
                x = layer(x, layer_bias)
            memory = self.encoder_norm(x)

        return memory, src_key_padding_mask

    def predict_formula(self, memory: torch.Tensor) -> torch.Tensor:
        prec_mem = memory[:, :self.n_prec_tokens, :].mean(dim=1)
        return self.formula_head(prec_mem)

    def forward(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        tgt_tokens: torch.Tensor,
        return_memory: bool = False,
    ):
        memory, src_key_padding_mask = self.encode(features, mzs, ints, lengths)
        logits = self.smiles_decoder(tgt_tokens, mem=memory, mem_pad=src_key_padding_mask)
        return (logits, memory) if return_memory else logits

    @torch.no_grad()
    def generate(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        max_len: Optional[int] = None,
        num_samples: int = 1,
        temperature: float = 0.0,
        top_p: float = 1.0,
        return_logprobs: bool = False,
        multi_temp_schedule: Optional[bool] = None,
    ):
        self.eval()
        max_len = self.cfg.max_gen_len if max_len is None else max_len
        use_mt = bool(getattr(self.cfg, "use_multi_temp_schedule", False)) if multi_temp_schedule is None else bool(multi_temp_schedule)
        B = features.shape[0]

        memory, src_key_padding_mask = self.encode(features, mzs, ints, lengths)
        mem_kvs = self.smiles_decoder.precompute_mem_kv(memory, num_samples=num_samples)
        if num_samples > 1:
            src_key_padding_mask = src_key_padding_mask.repeat_interleave(num_samples, dim=0)

        total_B = B * num_samples
        generated = torch.full((total_B, 1), self.bos_idx, dtype=torch.long, device=features.device)
        finished = torch.zeros(total_B, dtype=torch.bool, device=features.device)
        seq_logprob = torch.zeros(total_B, dtype=torch.float32, device=features.device)
        kv_caches = [[None, None] for _ in range(len(self.smiles_decoder.blocks))]

        if use_mt and num_samples >= 4:
            t_per_s = torch.empty(num_samples, dtype=torch.float32, device=features.device)
            p_per_s = torch.empty(num_samples, dtype=torch.float32, device=features.device)
            n_low = max(1, int(round(0.35 * (num_samples - 1))))
            n_mid = max(1, int(round(0.35 * (num_samples - 1))))
            t_per_s[0] = 0.0
            p_per_s[0] = 1.0
            t_per_s[1 : 1 + n_low] = 0.55
            p_per_s[1 : 1 + n_low] = 0.90
            t_per_s[1 + n_low : 1 + n_low + n_mid] = 0.80
            p_per_s[1 + n_low : 1 + n_low + n_mid] = 0.92
            t_per_s[1 + n_low + n_mid :] = 1.00
            p_per_s[1 + n_low + n_mid :] = 0.95
            t_vec = t_per_s.repeat(B).unsqueeze(1)
            p_vec = p_per_s.repeat(B).unsqueeze(1)
            greedy_mask = (t_vec.squeeze(1) <= 0.0)
        else:
            t_vec = None
            p_vec = None
            greedy_mask = None

        for step in range(max_len):
            next_logits = self.smiles_decoder.forward_step(
                generated[:, -1:], step, kv_caches, mem_pad=src_key_padding_mask, mem_kvs=mem_kvs
            )
            next_logits = torch.nan_to_num(next_logits.float(), nan=-1e4, posinf=1e4, neginf=-1e4)
            token_logprobs = torch.log_softmax(next_logits, dim=-1)

            if t_vec is not None:
                safe_t = t_vec.clamp(min=0.1)
                logits_scaled = next_logits / safe_t
                sorted_logits, sorted_indices = torch.sort(logits_scaled, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > p_vec
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = False
                indices_to_remove = torch.zeros_like(logits_scaled, dtype=torch.bool).scatter_(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits_scaled = logits_scaled.masked_fill(indices_to_remove, -float("inf"))
                probs = torch.softmax(logits_scaled, dim=-1)
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)
                row_sums = probs.sum(dim=-1, keepdim=True)
                probs = torch.where(row_sums > 1e-12, probs / row_sums.clamp(min=1e-12), torch.full_like(probs, 1.0 / probs.shape[-1]))
                sampled_tokens = torch.multinomial(probs, num_samples=1)
                argmax_tokens = torch.argmax(next_logits, dim=-1, keepdim=True)
                next_tokens = torch.where(greedy_mask.unsqueeze(1), argmax_tokens, sampled_tokens)
            elif temperature > 0.0:
                logits_scaled = next_logits / temperature
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits_scaled, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = False
                    indices_to_remove = torch.zeros_like(logits_scaled, dtype=torch.bool).scatter_(
                        1, sorted_indices, sorted_indices_to_remove
                    )
                    logits_scaled = logits_scaled.masked_fill(indices_to_remove, -float("inf"))
                probs = torch.softmax(logits_scaled, dim=-1)
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)
                row_sums = probs.sum(dim=-1, keepdim=True)
                probs = torch.where(row_sums > 1e-12, probs / row_sums.clamp(min=1e-12), torch.full_like(probs, 1.0 / probs.shape[-1]))
                next_tokens = torch.multinomial(probs, num_samples=1)
            else:
                next_tokens = torch.argmax(next_logits, dim=-1, keepdim=True)

            step_lp = token_logprobs.gather(1, next_tokens).squeeze(1)
            seq_logprob = seq_logprob + torch.where(finished, torch.zeros_like(step_lp), step_lp)

            next_tokens = torch.where(finished.unsqueeze(1), torch.full_like(next_tokens, self.pad_idx), next_tokens)
            generated = torch.cat([generated, next_tokens], dim=1)

            finished = finished | (next_tokens.squeeze(1) == self.eos_idx)
            if finished.all():
                break

        if num_samples > 1:
            generated = generated.view(B, num_samples, -1)
            seq_logprob = seq_logprob.view(B, num_samples)
        return (generated, seq_logprob) if return_logprobs else generated

    @torch.no_grad()
    def generate_consensus(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        num_samples: int = 16,
        max_len: Optional[int] = None,
        M_per_mol: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Multi-spectrum (55% MoE + 45% PoE) Consensus Decoding across B_mol molecules each having M_per_mol spectra."""
        self.eval()
        max_len = self.cfg.max_gen_len if max_len is None else max_len
        total_spec = features.shape[0]
        M = int(M_per_mol) if M_per_mol is not None else total_spec
        B_mol = total_spec // M
        device = features.device

        memory, src_key_padding_mask = self.encode(features, mzs, ints, lengths)
        mem_kvs = self.smiles_decoder.precompute_mem_kv(memory, num_samples=num_samples)
        if num_samples > 1:
            src_key_padding_mask = src_key_padding_mask.repeat_interleave(num_samples, dim=0)

        total_B = total_spec * num_samples
        mol_B = B_mol * num_samples
        generated = torch.full((total_B, 1), self.bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(mol_B, dtype=torch.bool, device=device)
        seq_logprob = torch.zeros(mol_B, dtype=torch.float32, device=device)
        kv_caches = [[None, None] for _ in range(len(self.smiles_decoder.blocks))]

        t_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
        p_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
        t_per_s[0] = 0.0
        p_per_s[0] = 1.0
        if num_samples > 1:
            n_low = max(1, (num_samples - 1) // 3)
            n_mid = max(1, (num_samples - 1) // 3)
            t_per_s[1 : 1 + n_low] = 0.55
            p_per_s[1 : 1 + n_low] = 0.90
            t_per_s[1 + n_low : 1 + n_low + n_mid] = 0.80
            p_per_s[1 + n_low : 1 + n_low + n_mid] = 0.92
            t_per_s[1 + n_low + n_mid :] = 0.95
            p_per_s[1 + n_low + n_mid :] = 0.95
        t_vec = t_per_s.repeat(B_mol).unsqueeze(1)
        p_vec = p_per_s.repeat(B_mol).unsqueeze(1)

        log_M = math.log(max(M, 1))
        for step in range(max_len):
            next_logits = self.smiles_decoder.forward_step(
                generated[:, -1:], step, kv_caches, mem_pad=src_key_padding_mask, mem_kvs=mem_kvs
            )
            next_logits = torch.nan_to_num(next_logits.float(), nan=-1e4, posinf=1e4, neginf=-1e4)
            spec_lps = torch.log_softmax(next_logits, dim=-1).view(B_mol, M, num_samples, -1)
            moe_lps = torch.logsumexp(spec_lps, dim=1) - log_M
            poe_lps = spec_lps.mean(dim=1)
            cons_logits = (0.55 * moe_lps + 0.45 * poe_lps).reshape(mol_B, -1)
            cons_token_lps = torch.log_softmax(cons_logits, dim=-1)

            safe_t = t_vec.clamp(min=0.1)
            logits_scaled = cons_logits / safe_t
            sorted_logits, sorted_indices = torch.sort(logits_scaled, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > p_vec
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            indices_to_remove = torch.zeros_like(logits_scaled, dtype=torch.bool).scatter_(
                1, sorted_indices, sorted_indices_to_remove
            )
            logits_scaled = logits_scaled.masked_fill(indices_to_remove, -float("inf"))
            probs = torch.softmax(logits_scaled, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)
            row_sums = probs.sum(dim=-1, keepdim=True)
            probs = torch.where(row_sums > 1e-12, probs / row_sums.clamp(min=1e-12), torch.full_like(probs, 1.0 / probs.shape[-1]))
            sampled_tokens = torch.multinomial(probs, num_samples=1)
            argmax_tokens = torch.argmax(cons_logits, dim=-1, keepdim=True)
            next_tokens = torch.where((t_vec <= 0.0), argmax_tokens, sampled_tokens)

            step_lp = cons_token_lps.gather(1, next_tokens).squeeze(1)
            seq_logprob = seq_logprob + torch.where(finished, torch.zeros_like(step_lp), step_lp)

            next_tokens = torch.where(finished.unsqueeze(1), torch.full_like(next_tokens, self.pad_idx), next_tokens)
            next_tokens_rep = next_tokens.view(B_mol, 1, num_samples, 1).expand(B_mol, M, num_samples, 1).reshape(total_B, 1)
            generated = torch.cat([generated, next_tokens_rep], dim=1)

            finished = finished | (next_tokens.squeeze(1) == self.eos_idx)
            if finished.all():
                break

        cons_seqs = generated.view(B_mol, M, num_samples, -1)[:, 0, :, :]
        return cons_seqs, seq_logprob.view(B_mol, num_samples)

    @torch.no_grad()
    def score_candidates_teacher_forced(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        dec_in_ids: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Computes exact sequence log-probabilities (M, K) for K candidates across M spectra."""
        self.eval()
        M = features.shape[0]
        K, L = dec_in_ids.shape
        memory, src_key_padding_mask = self.encode(features, mzs, ints, lengths)
        mem_rep = memory.repeat_interleave(K, dim=0)
        pad_rep = src_key_padding_mask.repeat_interleave(K, dim=0)
        dec_rep = dec_in_ids.repeat(M, 1)
        tgt_rep = target_ids.repeat(M, 1)

        logits = self.smiles_decoder(dec_rep, mem=mem_rep, mem_pad=pad_rep)
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        tok_lp = log_probs.gather(-1, tgt_rep.unsqueeze(-1)).squeeze(-1)
        valid_mask = (tgt_rep != self.pad_idx).float()
        seq_lp = (tok_lp * valid_mask).sum(dim=-1).view(M, K)
        return seq_lp


# ==============================================================================
# Candidate Pooling, Sub-Dalton LSE Ranking & CASMI MRR@25 Evaluation
# ==============================================================================
NEUTRAL_MASS_COL = 7
LIB_WEIGHT = 0.0
LIB_THRESH = 0.6
LIB_MZ_TOL = 0.01
LIB_ROWS_PER_CAND = 32
LIB_MAX_CANDS = 100

_TAUTOMER_CANON = rdMolStandardize.TautomerEnumerator()
_TAUTOMER_CANON.SetMaxTransforms(200)
_TAUTOMER_CANON.SetMaxTautomers(200)
_cand_cache: Dict[str, Optional[Tuple[str, str, float]]] = {}
_metric_key_cache: Dict[str, Optional[str]] = {}
_frag_neutral_cache: Dict[str, np.ndarray] = {}
_PT = Chem.GetPeriodicTable()


def _canon_tautomer_ik14(mol_no_stereo) -> Optional[str]:
    try:
        ik14 = Chem.MolToInchiKey(mol_no_stereo)[:14]
    except Exception:
        ik14 = ""
    cache_k = ik14 or Chem.MolToSmiles(mol_no_stereo, canonical=True)
    if cache_k not in _metric_key_cache:
        key = ik14 or None
        try:
            cmol = _TAUTOMER_CANON.Canonicalize(mol_no_stereo)
            if cmol is not None:
                key = Chem.MolToInchiKey(cmol)[:14] or key
        except (ValueError, RuntimeError, TypeError):
            pass
        if len(_metric_key_cache) > 150_000:
            _metric_key_cache.clear()
        _metric_key_cache[cache_k] = key
    return _metric_key_cache[cache_k]


def metric_key(smi: str) -> Optional[str]:
    if not smi or not isinstance(smi, str):
        return None
    if smi in _cand_cache:
        info = _cand_cache[smi]
        return info[1] if info is not None else None
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return _canon_tautomer_ik14(mol)
    except (ValueError, RuntimeError, TypeError):
        return None


def parse_smiles_uncached(smi: str) -> Optional[Tuple[str, str, float]]:
    if not smi or not isinstance(smi, str):
        return None
    smi = smi.strip()
    if not smi:
        return None
    try:
        mol = Chem.MolFromSmiles(smi, sanitize=True)
        if mol is None:
            return None
        c_smi = Chem.MolToSmiles(mol, canonical=True)
        mw = float(ExactMolWt(mol))
        Chem.RemoveStereochemistry(mol)
        mk = _canon_tautomer_ik14(mol)
        if not mk:
            return None
        return c_smi, mk, mw
    except Exception:
        return None


def parse_candidate(raw_smi: str) -> Optional[Tuple[str, str, float]]:
    if raw_smi not in _cand_cache:
        if len(_cand_cache) > 150_000:
            _cand_cache.clear()
        _cand_cache[raw_smi] = parse_smiles_uncached(raw_smi)
    return _cand_cache[raw_smi]


def compute_casmi_mrr_exact(sol_df: pd.DataFrame, sub_df: pd.DataFrame, max_k: int = 25) -> float:
    """Official CASMI MRR@25 using RemoveStereochemistry + TautomerEnumerator canonical InChIKey14."""
    rr = []
    for truth_smi, pred_str in zip(sol_df["smiles"], sub_df["smiles"]):
        tk = metric_key(str(truth_smi))
        if not tk or not isinstance(pred_str, str) or not pred_str.strip():
            rr.append(0.0)
            continue
        cands = [c.strip() for c in pred_str.split(";") if c.strip()][:max_k]
        hit_rank = None
        seen_k = set()
        dedup_rank = 0
        for c in cands:
            ck = metric_key(c)
            if ck is None or ck in seen_k:
                continue
            seen_k.add(ck)
            dedup_rank += 1
            if ck == tk:
                hit_rank = dedup_rank
                break
        rr.append(1.0 / hit_rank if hit_rank is not None else 0.0)
    return float(np.mean(rr)) if rr else 0.0


def neutral_mass_by_molecule(features: np.ndarray, rows: np.ndarray, mol_ids) -> Dict[Any, float]:
    masses = np.asarray(features[np.asarray(rows), NEUTRAL_MASS_COL], dtype=np.float64)
    return pd.Series(masses).groupby(np.asarray(mol_ids)).median().to_dict()


def lib_boost(sim: float, weight: float = 0.0) -> float:
    return weight * max(0.0, sim - LIB_THRESH) / max(1e-6, 1.0 - LIB_THRESH)


def _cand_lse(e: dict) -> float:
    lps = e.get("lps")
    if not lps:
        return float(e["lp"]) / max(1, int(e["votes"]))
    arr = np.asarray(lps, dtype=np.float64)
    m = float(arr.max())
    return m + math.log(float(np.exp(arr - m).sum()))


def clean_peaks(mz, it, max_peaks=150, rel_floor=0.01):
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(it) == 0:
        return mz, it
    keep = it >= rel_floor * it.max()
    mz, it = mz[keep], it[keep]
    if len(it) > max_peaks:
        top = np.argpartition(-it, max_peaks)[:max_peaks]
        mz, it = mz[top], it[top]
    o = np.argsort(mz)
    mz, it = mz[o], it[o] / it[o].sum()
    s = -(it * np.log(it)).sum()
    if s < 3.0:
        it = it ** (0.25 + 0.25 * s)
        it = it / it.sum()
    return mz, it


@njit
def entropy_similarity(a_mz, a_p, b_mz, b_p, tol):
    i = 0
    j = 0
    s_ab = 0.0
    s_a = 0.0
    s_b = 0.0
    for v in a_p:
        s_a -= v * np.log(v)
    for v in b_p:
        s_b -= v * np.log(v)
    while i < len(a_mz) or j < len(b_mz):
        if j >= len(b_mz) or (i < len(a_mz) and a_mz[i] < b_mz[j] - tol):
            v = 0.5 * a_p[i]
            i += 1
        elif i >= len(a_mz) or b_mz[j] < a_mz[i] - tol:
            v = 0.5 * b_p[j]
            j += 1
        else:
            v = 0.5 * (a_p[i] + b_p[j])
            i += 1
            j += 1
        s_ab -= v * np.log(v)
    return max(0.0, min(1.0, 1.0 - (2.0 * s_ab - s_a - s_b) / np.log(4.0)))


def query_spectra(mzs, ints, offsets, lengths, rows):
    out = []
    for r in rows:
        a = int(offsets[r])
        b = a + int(lengths[r])
        q = clean_peaks(mzs[a:b], ints[a:b])
        if len(q[0]):
            out.append(q)
    return out


def compute_neutral_subfragment_masses(smi: str) -> np.ndarray:
    """First-principles graph cleavage: exact monoisotopic masses of connected subgraphs from 1-bond acyclic & 2-bond ring cuts."""
    if smi in _frag_neutral_cache:
        return _frag_neutral_cache[smi]
    res_arr = np.empty(0, dtype=np.float64)
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            _frag_neutral_cache[smi] = res_arr
            return res_arr
        n_atoms = mol.GetNumAtoms()
        if n_atoms < 3 or n_atoms > 110:
            _frag_neutral_cache[smi] = res_arr
            return res_arr

        w = np.empty(n_atoms, dtype=np.float64)
        for i in range(n_atoms):
            at = mol.GetAtomWithIdx(i)
            w[i] = _PT.GetMostCommonIsotopeMass(at.GetAtomicNum()) + at.GetTotalNumHs() * 1.007825032
        total_m = float(w.sum())

        adj: List[List[Tuple[int, int]]] = [[] for _ in range(n_atoms)]
        acyclic_bonds = []
        for b in mol.GetBonds():
            bi = b.GetIdx()
            u = b.GetBeginAtomIdx()
            v = b.GetEndAtomIdx()
            adj[u].append((v, bi))
            adj[v].append((u, bi))
            if not b.IsInRing():
                acyclic_bonds.append((bi, u, v))

        sub_masses = []
        single_subst_masses = []

        def _comp_mass(start_u: int, target_v: int, skip_b1: int, skip_b2: int = -1) -> float:
            visited = 1 << start_u
            stack = [start_u]
            m_sum = w[start_u]
            while stack:
                curr = stack.pop()
                for nxt, b_idx in adj[curr]:
                    if b_idx == skip_b1 or b_idx == skip_b2:
                        continue
                    bit = 1 << nxt
                    if not (visited & bit):
                        if nxt == target_v:
                            return -1.0
                        visited |= bit
                        m_sum += w[nxt]
                        stack.append(nxt)
            return m_sum

        for bi, u, v in acyclic_bonds:
            m1 = _comp_mass(u, v, bi)
            if m1 > 0.0:
                m2 = total_m - m1
                sub_masses.append(m1)
                sub_masses.append(m2)
                s_min = min(m1, m2)
                if 12.0 <= s_min <= 0.45 * total_m:
                    single_subst_masses.append(s_min)

        for b_ring in mol.GetRingInfo().BondRings():
            r_len = len(b_ring)
            if 3 <= r_len <= 8:
                for i in range(r_len):
                    b1 = b_ring[i]
                    b1_obj = mol.GetBondWithIdx(b1)
                    u1, v1 = b1_obj.GetBeginAtomIdx(), b1_obj.GetEndAtomIdx()
                    for j in range(i + 1, r_len):
                        b2 = b_ring[j]
                        m1 = _comp_mass(u1, v1, b1, b2)
                        if m1 > 0.0:
                            sub_masses.append(m1)
                            sub_masses.append(total_m - m1)

        if len(single_subst_masses) > 1:
            uniq_s = sorted(set(round(x, 4) for x in single_subst_masses))[:10]
            for i in range(len(uniq_s)):
                for j in range(i, len(uniq_s)):
                    rem = total_m - (uniq_s[i] + uniq_s[j])
                    if rem >= 30.0:
                        sub_masses.append(rem)

        for loss in (18.010565, 27.994915, 43.989829, 17.026549, 15.023475, 32.026215):
            if total_m - loss >= 30.0:
                sub_masses.append(total_m - loss)

        if sub_masses:
            arr = np.asarray(sub_masses, dtype=np.float64)
            arr = arr[(arr >= 25.0) & (arr <= total_m - 12.0)]
            if len(arr) > 0:
                arr = np.unique(np.round(arr, 4))
                res_arr = arr
    except Exception:
        pass
    if len(_frag_neutral_cache) > 80_000:
        _frag_neutral_cache.clear()
    _frag_neutral_cache[smi] = res_arr
    return res_arr


def score_pools_fragments(
    pools: Dict[Any, Dict[str, dict]],
    rows: np.ndarray,
    row_mols: np.ndarray,
    mzs_flat: np.ndarray,
    ints_flat: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    features_mmap: np.ndarray,
    adduct_arr: np.ndarray,
    neutral_by_mol: Dict[Any, float],
    cfg: S2SConfig,
) -> int:
    """Computes physical in-silico bond-cleavage MS2 peak explanation score for each candidate in pool."""
    tol = float(getattr(cfg, "frag_mz_tol_da", 0.012))
    inv_2sig2 = 1.0 / max(2.0 * ((0.55 * tol) ** 2), 1e-8)
    n_scored = 0

    mol_to_rows: Dict[Any, List[int]] = {}
    for r, m in zip(rows, row_mols):
        mol_to_rows.setdefault(m, []).append(int(r))

    for m, pool in pools.items():
        if not pool:
            continue
        m_rows = mol_to_rows.get(m, [])
        if not m_rows:
            continue
        nm = neutral_by_mol.get(m, 0.0)
        obs_spectra = []
        for r in m_rows:
            a = int(offsets[r])
            b = a + int(lengths[r])
            if b <= a:
                continue
            prec = float(features_mmap[r, 1])
            ion_mode = float(features_mmap[r, 0])
            adduct_s = str(adduct_arr[r]) if adduct_arr is not None else "[M+H]+"
            qm, qp = clean_peaks(mzs_flat[a:b], ints_flat[a:b], max_peaks=80, rel_floor=0.005)
            frag_mask = (qm >= 30.0) & (qm < prec - 12.0)
            if int(frag_mask.sum()) < 2:
                continue
            fq_m = qm[frag_mask]
            fq_w = np.sqrt(qp[frag_mask])
            fq_w = fq_w / max(float(fq_w.sum()), 1e-8)
            obs_spectra.append((fq_m, fq_w, ion_mode, adduct_s, max(prec, 100.0)))

        if not obs_spectra:
            continue

        for ik, e in pool.items():
            if nm > 0 and abs(e["mass"] - nm) > cfg.mass_tol_da:
                e["frag_score"] = 0.0
                continue
            sub_m = compute_neutral_subfragment_masses(e["smiles"])
            if len(sub_m) == 0:
                e["frag_score"] = 0.0
                continue

            spec_scores = []
            cand_m = float(e["mass"])
            losses = cand_m - sub_m
            losses = losses[(losses >= 14.0) & (losses <= 0.65 * cand_m)]
            for fq_m, fq_w, ion_mode, adduct_s, prec_mz in obs_spectra:
                if ion_mode > 0.5:
                    shifts = [1.007276, -0.000549, -1.008374, 2.015101, 1.007276 - 18.010565]
                    if "Na" in adduct_s:
                        shifts.append(22.989221)
                else:
                    shifts = [-1.007276, 0.000549, -2.015101, -1.007276 - 18.010565]
                ion_frags = [sub_m + s for s in shifts]
                if len(losses) > 0:
                    for dl in (-1.007825, 0.0, 1.007825):
                        ion_frags.append(prec_mz - (losses + dl))
                theo = np.unique(np.round(np.concatenate(ion_frags), 4))
                theo = theo[(theo >= 25.0) & (theo < prec_mz - 10.0)]
                if len(theo) == 0:
                    continue
                idx = np.searchsorted(theo, fq_m)
                idx_r = np.clip(idx, 0, len(theo) - 1)
                idx_l = np.clip(idx - 1, 0, len(theo) - 1)
                dm = np.minimum(np.abs(fq_m - theo[idx_r]), np.abs(fq_m - theo[idx_l]))
                hit = np.where(dm <= tol, np.exp(-dm * dm * inv_2sig2), 0.0)
                explained = float(np.sum(fq_w * hit))
                expected_bg = min(0.30, len(theo) * (1.2 * tol) / max(prec_mz, 150.0))
                spec_scores.append(explained - expected_bg)

            e["frag_score"] = float(np.mean(spec_scores)) if spec_scores else 0.0
            n_scored += 1
    return n_scored


def augment_pools_with_consensus(
    gen_model: SpectralSmilesTransformer,
    eval_ds: MassSpecDataset,
    row_mol_ids: np.ndarray,
    pools: Dict[Any, Dict[str, dict]],
    smiles_tokenizer: SmilesTokenizer,
    cfg: S2SConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Tuple[int, int]:
    """Runs batched multi-spectrum (55% MoE + 45% PoE) consensus decoding for molecules with M >= 2 spectra."""
    gen_model.eval()
    mol_to_ds_idx: Dict[Any, List[int]] = {}
    for ds_i, m in enumerate(row_mol_ids):
        mol_to_ds_idx.setdefault(m, []).append(ds_i)

    by_m_count: Dict[int, List[Tuple[Any, List[int]]]] = {}
    for m, ds_indices in mol_to_ds_idx.items():
        if len(ds_indices) >= 2:
            by_m_count.setdefault(len(ds_indices), []).append((m, ds_indices))

    n_cons_sampled = 0
    n_cons_new = 0
    num_s = int(getattr(cfg, "num_consensus_samples", 16))
    mol_bs = max(1, 32 // max(1, num_s // 8))
    with torch.no_grad():
        for M_spec, m_group in sorted(by_m_count.items()):
            for start_i in range(0, len(m_group), mol_bs):
                chunk = m_group[start_i : start_i + mol_bs]
                flat_indices = [idx for _, ds_idxs in chunk for idx in ds_idxs]
                batch_items = [eval_ds[i] for i in flat_indices]
                b = collate_spectral_batch(batch_items, pad_idx=smiles_tokenizer.pad_idx)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    toks, lps = gen_model.generate_consensus(
                        b["features"].to(device),
                        b["mzs"].to(device),
                        b["intensities"].to(device),
                        b["lengths"].to(device),
                        num_samples=num_s,
                        max_len=cfg.max_gen_len,
                        M_per_mol=M_spec,
                    )
                toks_list = toks.cpu().tolist()
                lps_arr = lps.float().cpu().numpy()
                for m_i, (m, _) in enumerate(chunk):
                    pool = pools.setdefault(m, {})
                    for s_i in range(num_s):
                        n_cons_sampled += 1
                        info = parse_candidate(smiles_tokenizer.decode(toks_list[m_i][s_i]))
                        if info is None:
                            continue
                        smi, mk, mass = info
                        lp_val = float(lps_arr[m_i, s_i])
                        ent = pool.get(mk)
                        vote_w = max(1, M_spec // 2) if s_i == 0 else 1
                        if ent is None:
                            n_cons_new += 1
                            pool[mk] = {
                                "smiles": smi,
                                "mass": mass,
                                "votes": vote_w,
                                "lp": lp_val * vote_w,
                                "best_lp": lp_val,
                                "lps": [lp_val],
                                "cons_lp": lp_val,
                            }
                        else:
                            ent["votes"] += vote_w
                            ent["lp"] += lp_val * vote_w
                            ent["lps"].append(lp_val)
                            ent["cons_lp"] = max(float(ent.get("cons_lp", -1e9)), lp_val)
                            if lp_val > ent["best_lp"]:
                                ent["best_lp"] = lp_val
                                ent["smiles"] = smi
    return n_cons_sampled, n_cons_new


def rescore_pools_teacher_forced(
    gen_model: SpectralSmilesTransformer,
    eval_ds: MassSpecDataset,
    row_mol_ids: np.ndarray,
    pools: Dict[Any, Dict[str, dict]],
    neutral_by_mol: Dict[Any, float],
    smiles_tokenizer: SmilesTokenizer,
    cfg: S2SConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> int:
    """Evaluates exact teacher-forced log-likelihood of top-K candidates across all M spectra of each molecule."""
    gen_model.eval()
    mol_to_ds_idx: Dict[Any, List[int]] = {}
    for ds_i, m in enumerate(row_mol_ids):
        mol_to_ds_idx.setdefault(m, []).append(ds_i)

    top_k = int(getattr(cfg, "tf_rescore_top_k", 48))
    n_rescored = 0
    with torch.no_grad():
        for m, pool in pools.items():
            if not pool:
                continue
            ds_indices = mol_to_ds_idx.get(m, [])
            if not ds_indices:
                continue
            nm = neutral_by_mol.get(m, 0.0)
            cands = sorted(
                pool.items(),
                key=lambda kv: (
                    0 if (nm > 0 and abs(kv[1]["mass"] - nm) <= cfg.mass_tol_da) else 1,
                    -kv[1]["votes"],
                    -kv[1]["best_lp"],
                ),
            )[:top_k]

            valid_cands = []
            dec_rows = []
            tgt_rows = []
            for ik, e in cands:
                toks = smiles_tokenizer.tokenize(e["smiles"])
                if not toks or len(toks) > cfg.max_smiles_len - 1:
                    continue
                tids = [smiles_tokenizer.token_to_id.get(t, smiles_tokenizer.unk_idx) for t in toks]
                valid_cands.append((ik, e))
                dec_rows.append([smiles_tokenizer.bos_idx] + tids)
                tgt_rows.append(tids + [smiles_tokenizer.eos_idx])

            if not valid_cands:
                continue

            K = len(valid_cands)
            max_L = max(len(r) for r in dec_rows)
            dec_tensor = torch.full((K, max_L), smiles_tokenizer.pad_idx, dtype=torch.long, device=device)
            tgt_tensor = torch.full((K, max_L), smiles_tokenizer.pad_idx, dtype=torch.long, device=device)
            for k_i, (dr, tr) in enumerate(zip(dec_rows, tgt_rows)):
                dec_tensor[k_i, :len(dr)] = torch.tensor(dr, dtype=torch.long, device=device)
                tgt_tensor[k_i, :len(tr)] = torch.tensor(tr, dtype=torch.long, device=device)

            batch_items = [eval_ds[i] for i in ds_indices]
            b = collate_spectral_batch(batch_items, pad_idx=smiles_tokenizer.pad_idx)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                seq_lp = gen_model.score_candidates_teacher_forced(
                    b["features"].to(device),
                    b["mzs"].to(device),
                    b["intensities"].to(device),
                    b["lengths"].to(device),
                    dec_tensor,
                    tgt_tensor,
                )
            seq_lp_np = seq_lp.float().cpu().numpy()
            probs_np = np.exp(np.clip(seq_lp_np, -30.0, 0.0))
            mean_probs = probs_np.mean(axis=0)
            lme_lps = np.log(np.clip(mean_probs, 1e-13, 1.0))
            mean_lps = 0.70 * lme_lps + 0.30 * np.clip(seq_lp_np, -18.0, 0.0).mean(axis=0)
            max_lps = seq_lp_np.max(axis=0)
            geom_probs = np.exp(np.clip(mean_lps, -30.0, 0.0))

            for k_i, (ik, e) in enumerate(valid_cands):
                e["tf_prob_mean"] = float(mean_probs[k_i])
                e["tf_geom_prob"] = float(geom_probs[k_i])
                e["tf_mean_lp"] = float(mean_lps[k_i])
                e["tf_max_lp"] = float(max_lps[k_i])
                if float(max_lps[k_i]) > float(e.get("best_lp", -1e9)):
                    e["best_lp"] = float(max_lps[k_i])
                n_rescored += 1
    return n_rescored


def rank_pool(
    pool: Dict[str, dict],
    neutral_mass: float,
    exclude: frozenset,
    cfg: S2SConfig,
    lib_sim: Optional[Dict[str, float]] = None,
) -> List[Tuple[str, str, str]]:
    max_candidates = cfg.max_candidates
    lw = float(getattr(cfg, "lib_weight", 0.0))
    have_mass = neutral_mass is not None and np.isfinite(neutral_mass) and neutral_mass > 0
    lib_sim = lib_sim or {}
    vmax = max((e["votes"] for e in pool.values()), default=1)

    use_cmp = bool(getattr(cfg, "use_continuous_mass_prior", False))
    use_tf = bool(getattr(cfg, "use_teacher_forced_rescoring", False))
    use_frag = bool(getattr(cfg, "use_fragment_reranker", False))

    if not (use_cmp or use_tf or use_frag):
        tiers = getattr(cfg, "mass_tiers_da", (0.0025, 0.010, cfg.mass_tol_da))
        entries = [
            (ik, e)
            for ik, e in sorted(
                pool.items(),
                key=lambda kv: (
                    -(kv[1]["votes"] / vmax + lib_boost(lib_sim.get(kv[0], 0.0), lw)),
                    -_cand_lse(kv[1]),
                    -kv[1]["lp"] / max(1, kv[1]["votes"]),
                ),
            )
            if ik not in exclude
        ]
    else:
        tiers = (0.0025, 0.0060, 0.0150, cfg.mass_tol_da) if use_cmp else getattr(cfg, "mass_tiers_da", (0.0025, 0.010, cfg.mass_tol_da))
        sig_m = max(float(getattr(cfg, "mass_sigma_da", 0.0035)), 1e-4)
        w_m = float(getattr(cfg, "mass_prior_weight", 0.35))
        w_bp = float(getattr(cfg, "best_prob_weight", 0.75))
        w_tf_p = float(getattr(cfg, "tf_prob_weight", 0.85))
        w_tf_lp = float(getattr(cfg, "tf_mean_lp_weight", 0.25))
        w_frag = float(getattr(cfg, "frag_rerank_weight", 0.35))
        tf_pmax = max((float(e.get("tf_prob_mean", 0.0)) for e in pool.values()), default=0.0)
        tf_pmax = max(tf_pmax, 1e-6)

        def _score_entry(kv):
            ik, e = kv
            s = float(e["votes"]) / float(vmax) + lib_boost(lib_sim.get(ik, 0.0), lw)
            best_lp = float(e.get("best_lp", e["lp"] / max(1, e["votes"])))
            if use_cmp:
                s += w_bp * math.exp(max(best_lp, -25.0))
                if have_mass:
                    dm = abs(float(e["mass"]) - float(neutral_mass))
                    s -= w_m * min((dm / sig_m) ** 2, 16.0)
            if use_tf and "tf_prob_mean" in e:
                p_mean = float(e["tf_prob_mean"])
                p_geom = float(e["tf_geom_prob"])
                p_rel = p_mean / tf_pmax
                lp_norm = (max(float(e["tf_mean_lp"]), -15.0) + 15.0) / 15.0
                s += w_tf_p * (0.45 * p_rel + 0.35 * p_mean + 0.20 * p_geom)
                s += w_tf_lp * lp_norm
            if use_frag and "frag_score" in e:
                s += w_frag * float(e["frag_score"])
            return (-s, -_cand_lse(e), -best_lp)

        entries = [(ik, e) for ik, e in sorted(pool.items(), key=_score_entry) if ik not in exclude]

    ranked: List[Tuple[str, str, str]] = []
    seen = set()
    seen_metric = set()

    def push(smi, ik, src):
        if ik in seen or len(ranked) >= max_candidates:
            return
        seen.add(ik)
        mk = metric_key(smi)
        if mk is None or mk in seen_metric:
            return
        seen_metric.add(mk)
        ranked.append((smi, ik, src))

    if have_mass:
        for tol in tiers:
            for ik, e in entries:
                if abs(e["mass"] - neutral_mass) <= tol:
                    push(e["smiles"], ik, f"model_{int(round(tol * 1000))}mDa")
    else:
        for ik, e in entries:
            push(e["smiles"], ik, "model")
    for ik, e in entries:
        push(e["smiles"], ik, "model_off_mass")
    return ranked


def generate_candidate_pools(
    gen_model: SpectralSmilesTransformer,
    loader: DataLoader,
    row_mol_ids,
    num_samples: int,
    smiles_tokenizer: SmilesTokenizer,
    cfg: S2SConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
    log_every: int = 20,
):
    gen_model.eval()
    pools: Dict[Any, Dict[str, dict]] = {}
    n_sampled = n_valid = row = 0
    t0 = time.time()

    with torch.no_grad():
        for b_idx, b in enumerate(loader):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                toks, lps = gen_model.generate(
                    b["features"].to(device),
                    b["mzs"].to(device),
                    b["intensities"].to(device),
                    b["lengths"].to(device),
                    max_len=cfg.max_gen_len,
                    num_samples=num_samples,
                    temperature=cfg.sample_temperature,
                    top_p=cfg.sample_top_p,
                    return_logprobs=True,
                )
            toks = toks.cpu().tolist()
            lps = lps.float().cpu().numpy()

            for b_i in range(len(toks)):
                pool = pools.setdefault(row_mol_ids[row], {})
                for s_i in range(num_samples):
                    n_sampled += 1
                    info = parse_candidate(smiles_tokenizer.decode(toks[b_i][s_i]))
                    if info is None:
                        continue
                    n_valid += 1
                    smi, mk, mass = info
                    lp_val = float(lps[b_i, s_i])
                    ent = pool.get(mk)
                    if ent is None:
                        pool[mk] = {
                            "smiles": smi,
                            "mass": mass,
                            "votes": 1,
                            "lp": lp_val,
                            "best_lp": lp_val,
                            "lps": [lp_val],
                        }
                    else:
                        ent["votes"] += 1
                        ent["lp"] += lp_val
                        ent["lps"].append(lp_val)
                        if lp_val > ent["best_lp"]:
                            ent["best_lp"] = lp_val
                            ent["smiles"] = smi
                row += 1

            if (b_idx + 1) % log_every == 0 or (b_idx + 1) == len(loader):
                log(f"  gen batch [{b_idx + 1:4d}/{len(loader):4d}] | validity {100.0 * n_valid / max(n_sampled, 1):5.1f}% | {time.time() - t0:6.1f}s")
    return pools, n_sampled, n_valid


def push_to_kaggle_dataset(ckpt_path: Path, metrics_path: Path, dataset_slug: str, run_name: str, val_np_mrr: float):
    ds_dir = Path("/content/kaggle_ds")
    shutil.rmtree(ds_dir, ignore_errors=True)
    ds_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(ckpt_path, ds_dir / "spec2smiles_model.pt")
    shutil.copy(metrics_path, ds_dir / "metrics.json")
    meta = {
        "title": dataset_slug.split("/")[-1],
        "id": dataset_slug,
        "licenses": [{"name": "CC0-1.0"}],
    }
    json.dump(meta, open(ds_dir / "dataset-metadata.json", "w"), indent=2)

    st = subprocess.run(["kaggle", "datasets", "status", dataset_slug], capture_output=True, text=True)
    msg = f"{run_name}: val_np_MRR={val_np_mrr:.4f}"
    if st.returncode == 0 and "ready" in (st.stdout + st.stderr).lower():
        log(f"updating Kaggle dataset {dataset_slug} ({msg}) ...")
        r = subprocess.run(
            ["kaggle", "datasets", "version", "-p", str(ds_dir), "-m", msg, "--dir-mode", "zip"],
            capture_output=True, text=True,
        )
    else:
        log(f"creating private Kaggle dataset {dataset_slug} ({msg}) ...")
        r = subprocess.run(
            ["kaggle", "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"],
            capture_output=True, text=True,
        )
    log(f"kaggle dataset push rc={r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}")
    return r.returncode == 0


# ==============================================================================
# End-to-End Run Execution
# ==============================================================================
def run_experiment(run_spec: dict, data_dir: Path, lm_path: Path, out_dir: Path):
    name = run_spec["name"]
    hp = run_spec.get("hp", {})
    cfg = S2SConfig(**hp)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    log(f"[{name}] device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) | amp={amp_dtype}")

    # 1. Load arrays
    train_features_mmap = np.load(data_dir / "train_features.npy", mmap_mode="r")
    train_offsets = np.load(data_dir / "train_ms2_offsets.npy", mmap_mode="r")
    train_lengths = np.load(data_dir / "train_ms2_lengths.npy", mmap_mode="r")
    train_mzs = np.load(data_dir / "train_ms2_mzs_flat.npy", mmap_mode="r")
    train_ints = np.load(data_dir / "train_ms2_intensities_flat.npy", mmap_mode="r")
    df_train_targets = pq.read_table(data_dir / "train_targets.parquet").to_pandas()

    test_data = featurize_parquet(data_dir / "test.parquet", is_train=False)
    test_features_mmap = test_data["features"]
    test_offsets, test_lengths = test_data["offsets"], test_data["lengths"]
    test_mzs, test_ints = test_data["mzs"], test_data["ints"]
    df_test_meta = test_data["meta"]

    # 2. Pool selection (full physical precursor range [80, 1200] Da by default)
    N_train = len(df_train_targets)
    train_prec = np.asarray(train_features_mmap[:, 1], dtype=np.float64)
    test_prec = np.asarray(test_features_mmap[:, 1], dtype=np.float64)
    train_npeaks = np.asarray(train_lengths)

    if cfg.use_test_prec_window:
        prec_lo = float(test_prec.min()) - cfg.precursor_margin
        prec_hi = float(test_prec.max()) + cfg.precursor_margin
    else:
        prec_lo = float(cfg.prec_min_da)
        prec_hi = float(cfg.prec_max_da)
    test_adducts = sorted(df_test_meta["adduct"].astype(str).unique())

    lib_arr = df_train_targets["ingest_lib"].astype(str).to_numpy()
    adduct_arr = df_train_targets["adduct"].astype(str).to_numpy()
    smiles_arr = df_train_targets["normalized_smiles"].to_numpy()
    key_arr = df_train_targets["inchikey14"].to_numpy()

    in_window = (train_prec >= prec_lo) & (train_prec <= prec_hi)
    adduct_ok = np.isin(adduct_arr, test_adducts)
    valid_row = (train_npeaks >= 1) & pd.notna(smiles_arr) & pd.notna(key_arr)

    selected_libs = list(cfg.ingest_libs) if cfg.ingest_libs is not None else np.unique(lib_arr).tolist()
    pool_mask = valid_row & np.isin(lib_arr, selected_libs) & in_window
    if cfg.filter_to_test_adducts:
        pool_mask &= adduct_ok
    pool_pos = np.flatnonzero(pool_mask)

    token_re = re.compile(SmilesTokenizer.REGEX_PATTERN)
    pool_unique_smiles = pd.unique(smiles_arr[pool_pos])
    tok_len = {s: len(token_re.findall(s)) for s in pool_unique_smiles}
    too_long = np.fromiter((tok_len[s] > cfg.max_target_tokens for s in smiles_arr[pool_pos]), dtype=bool, count=len(pool_pos))
    pool_idx = pool_pos[~too_long]

    _cap = pd.DataFrame({"row": pool_idx, "key": key_arr[pool_idx], "e180": lib_arr[pool_idx] == "enveda-180"})
    _cap = _cap.sample(frac=1.0, random_state=cfg.seed).sort_values("e180", kind="stable")
    _cap["n"] = _cap.groupby("key", sort=False).cumcount()
    _only_e180 = _cap.groupby("key")["e180"].transform("all").to_numpy()
    _keep = _cap["n"].to_numpy() < np.where(_only_e180, cfg.enveda180_cap, cfg.max_spectra_per_mol)
    pool_idx = np.sort(_cap.loc[_keep, "row"].to_numpy())
    log(f"[{name}] capped pool (prec=[{prec_lo:.1f}, {prec_hi:.1f}] Da, filter_adducts={cfg.filter_to_test_adducts}, max_tok={cfg.max_target_tokens}): "
        f"{len(pool_idx):,} spectra | {pd.Series(key_arr[pool_idx]).nunique():,} molecules")

    # 3. Load Pretrained LM Checkpoint & Sync Config
    LM_CKPT = None
    if cfg.use_pretrained_lm:
        assert lm_path.exists(), f"Pretrained LM checkpoint not found at {lm_path}"
        LM_CKPT = torch.load(lm_path, map_location="cpu", weights_only=False)
        _dc = LM_CKPT.get("decoder_config") or {}
        _dm = LM_CKPT.get("dims") or {}
        cfg.d_model = int(_dc.get("d_model", _dm.get("d_model", cfg.d_model)))
        cfg.nhead = int(_dc.get("n_heads", _dm.get("nhead", cfg.nhead)))
        cfg.num_decoder_layers = int(_dc.get("n_layers", _dm.get("num_decoder_layers", cfg.num_decoder_layers)))
        cfg.ff_mult = float(_dc.get("ff_mult", _dm.get("ff_mult", cfg.ff_mult)))
        cfg.dim_feedforward = int(round(cfg.ff_mult * cfg.d_model))
        cfg.decoder_mlp = str(_dc.get("mlp", _dm.get("decoder_mlp", cfg.decoder_mlp)))
        cfg.decoder_pos = str(_dc.get("pos", _dm.get("decoder_pos", cfg.decoder_pos)))
        cfg.max_smiles_len = int(_dc.get("max_len", _dm.get("max_smiles_len", cfg.max_smiles_len)))
        if cfg.d_model >= 512 and cfg.num_encoder_layers < 6:
            cfg.num_encoder_layers = 6
        smiles_tokenizer = SmilesTokenizer(dict(LM_CKPT["token_to_id"]))
        log(f"[{name}] synced from {lm_path.name}: d_model={cfg.d_model}, nhead={cfg.nhead}, "
            f"dec_layers={cfg.num_decoder_layers}, mlp={cfg.decoder_mlp}, pos={cfg.decoder_pos}, vocab={len(smiles_tokenizer)}")
    else:
        smiles_tokenizer = SmilesTokenizer()

    # 4. Fixed validation splits & TESTING subsetting (identical to Cell 9)
    if cfg.TESTING:
        gss_subset = GroupShuffleSplit(n_splits=1, train_size=cfg.testing_data_fraction, random_state=cfg.seed)
        sub_pos, _ = next(gss_subset.split(pool_idx, groups=key_arr[pool_idx]))
        work_idx = pool_idx[sub_pos]
        log(f"[{name}] TESTING=True ({cfg.testing_data_fraction:.0%} of pool) -> {len(work_idx):,} working spectra")
    else:
        work_idx = pool_idx

    EVAL_ADDUCTS = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-", "[M+CH2O2-H]-"]
    NP_VAL_LIB = "enveda-np-examples"
    _all_keys = pd.unique(key_arr[pd.notna(key_arr)])
    _hash = pd.Series([int(hashlib.md5(str(k).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF for k in _all_keys], index=_all_keys)
    _key_s = pd.Series(key_arr)
    _row_ok = (pd.notna(key_arr) & np.isin(adduct_arr, EVAL_ADDUCTS) & (train_npeaks >= 3)
               & (train_prec >= 100) & (train_prec <= 1000))

    def _pick(rows, per_mol, n_mols=None):
        rows = np.asarray(rows, dtype=np.int64)
        df = pd.DataFrame({
            "row": rows, "key": key_arr[rows],
            "o": (rows.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32),
        })
        df = df.sort_values("o").groupby("key", sort=False).head(per_mol)
        if n_mols is not None:
            keep = _hash[pd.unique(df["key"])].sort_values().index[:n_mols]
            df = df[df["key"].isin(set(keep))]
        return np.sort(df["row"].to_numpy())

    _np_rows = np.flatnonzero((lib_arr == NP_VAL_LIB) & _row_ok)
    val_np_keys = set(key_arr[_np_rows])
    eval_np_rows = _pick(_np_rows, cfg.val_spectra_per_mol, n_mols=cfg.n_val_eval_molecules)

    val_novel_keys = set(_hash.index[_hash.to_numpy() < 0.02]) - val_np_keys
    eval_novel_rows = _pick(
        np.flatnonzero(_row_ok & _key_s.isin(val_novel_keys).to_numpy()),
        cfg.val_spectra_per_mol, n_mols=cfg.n_val_eval_molecules,
    )

    _seen_cand = set(_hash.index[(_hash.to_numpy() >= 0.02) & (_hash.to_numpy() < 0.04)]) - val_np_keys
    _sr = np.flatnonzero(_row_ok & (lib_arr == "enveda-180") & _key_s.isin(_seen_cand).to_numpy())
    _sr = _sr[pd.Series(key_arr[_sr]).map(pd.Series(key_arr[_sr]).value_counts()).to_numpy() >= 3]
    val_seen_idx = _pick(_sr, 2, n_mols=min(200, cfg.n_val_eval_molecules))

    _held = _key_s.isin(val_np_keys | val_novel_keys).to_numpy()
    train_idx = np.sort(np.setdiff1d(work_idx[~_held[work_idx]], val_seen_idx))
    val_idx = np.sort(work_idx[_key_s.iloc[work_idx].isin(val_novel_keys).to_numpy()])
    assert not (set(key_arr[train_idx]) & (val_np_keys | val_novel_keys)), "held-out molecules leaked into train"

    # 4b. Fit Bayesian Collision Energy Posterior Resolver strictly on train_idx (zero val/NP leakage)
    ce_cache_file = out_dir.parent / f"_ce_cache_t{int(cfg.TESTING)}_f{cfg.testing_data_fraction}_s{cfg.seed}.npz"
    if ce_cache_file.exists():
        _cec = np.load(ce_cache_file)
        train_ce_resolved = _cec["train_ce"]
        test_ce_resolved = _cec["test_ce"]
        log(f"[BayesianCE] loaded cached resolved CE arrays from {ce_cache_file.name}")
    else:
        ce_resolver = BayesianCollisionEnergyResolver(seed=cfg.seed).fit(
            train_idx, train_features_mmap, train_offsets, train_lengths, train_mzs, train_ints, adduct_arr, key_arr
        )
        active_train_eval_rows = (
            np.unique(np.concatenate([train_idx, val_idx, eval_np_rows, eval_novel_rows, val_seen_idx]))
            if cfg.TESTING
            else None
        )
        train_ce_resolved = ce_resolver.resolve(
            train_features_mmap, train_offsets, train_lengths, train_mzs, train_ints, adduct_arr,
            split_label="train_active" if cfg.TESTING else "train",
            only_rows=active_train_eval_rows,
        )
        test_adduct_arr = df_test_meta["adduct"].astype(str).to_numpy()
        test_ce_resolved = ce_resolver.resolve(
            test_features_mmap, test_offsets, test_lengths, test_mzs, test_ints, test_adduct_arr, split_label="test"
        )
        try:
            np.savez(ce_cache_file, train_ce=train_ce_resolved, test_ce=test_ce_resolved)
        except Exception:
            pass

    fit_rows = train_idx if len(train_idx) <= 500_000 else np.sort(np.random.default_rng(cfg.seed).choice(train_idx, 500_000, replace=False))
    fit_mat = np.nan_to_num(np.asarray(train_features_mmap[fit_rows], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    fit_mat[:, 2] = train_ce_resolved[fit_rows]
    feature_scaler = RobustFeatureScaler.fit(fit_mat[:, cfg.feature_idx], clip=cfg.robust_clip)

    _non_e180 = train_idx[lib_arr[train_idx] != "enveda-180"]
    train_fit_idx = np.concatenate([train_idx] + [_non_e180] * (cfg.non_e180_oversample - 1))

    # 5. Precompute tokenized SMILES variants across CPU cores (eliminates RDKit overhead inside DataLoader)
    t_var = time.time()
    active_smiles = pd.unique(smiles_arr[np.concatenate([train_idx, val_idx])]).tolist()
    if cfg.n_smiles_variants <= 0 or cfg.smiles_augment_p <= 0.0:
        smi_variants = {
            smi: [[smiles_tokenizer.token_to_id.get(t, smiles_tokenizer.unk_idx) for t in smiles_tokenizer.tokenize(smi)]]
            for smi in active_smiles
        }
    else:
        with Pool(
            max(1, os.cpu_count() or 4),
            initializer=_init_var_worker,
            initargs=(smiles_tokenizer.token_to_id, cfg.max_target_tokens, cfg.n_smiles_variants),
        ) as pool:
            var_pairs = pool.map(_build_smi_variants, active_smiles, chunksize=500)
        smi_variants = dict(var_pairs)
    log(f"[{name}] precomputed SMILES variants for {len(smi_variants):,} unique molecules in {time.time() - t_var:.1f}s "
        f"| train_fit_idx={len(train_fit_idx):,} | val_idx={len(val_idx):,}")

    ds_common = dict(
        features=train_features_mmap, offsets=train_offsets, lengths=train_lengths,
        mzs=train_mzs, ints=train_ints, smiles_arr=smiles_arr,
        max_peaks=cfg.max_peaks, min_peak_rel_int=cfg.min_peak_rel_int, min_keep_peaks=cfg.min_keep_peaks,
        feature_idx=cfg.feature_idx, scaler=feature_scaler,
        smi_variants=smi_variants, bos_idx=smiles_tokenizer.bos_idx, eos_idx=smiles_tokenizer.eos_idx,
        ce_override=train_ce_resolved,
    )
    train_dataset = MassSpecDataset(indices=train_fit_idx, augment_p=cfg.smiles_augment_p, **ds_common)
    val_dataset = MassSpecDataset(indices=val_idx, augment_p=0.0, **ds_common)

    collate_fn = partial(collate_spectral_batch, pad_idx=smiles_tokenizer.pad_idx)
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_fn,
        persistent_workers=(cfg.num_workers > 0 and cfg.epochs > 0),
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    # 6. Instantiate Model & Load Pretrained SmilesDecoder
    raw_model = SpectralSmilesTransformer(
        vocab_size=len(smiles_tokenizer),
        cfg=cfg,
        pad_idx=smiles_tokenizer.pad_idx,
        bos_idx=smiles_tokenizer.bos_idx,
        eos_idx=smiles_tokenizer.eos_idx,
    ).to(device)
    with torch.no_grad():
        raw_model.feat_median.copy_(torch.from_numpy(feature_scaler.median).to(device))
        raw_model.feat_scale.copy_(torch.from_numpy(feature_scaler.scale).to(device))

    _pretrained_dec_keys = set()
    if LM_CKPT is not None:
        _sd = LM_CKPT["state_dict"]
        _dec_own = raw_model.smiles_decoder.state_dict()
        _bad = [k for k in _sd if k not in _dec_own or _dec_own[k].shape != _sd[k].shape]
        assert not _bad, f"pretrained LM keys do not match smiles_decoder: {_bad[:5]}"
        _res = raw_model.smiles_decoder.load_state_dict(_sd, strict=False)
        assert not _res.unexpected_keys, f"unexpected keys in LM checkpoint: {_res.unexpected_keys[:5]}"
        _not_xattn = [k for k in _res.missing_keys if not (".ln_x." in k or ".xattn." in k or k.endswith(".x_gate"))]
        assert not _not_xattn, f"non-cross-attention decoder params missing from LM checkpoint: {_not_xattn[:5]}"
        _pretrained_dec_keys = {f"smiles_decoder.{k}" for k in _sd.keys()}
        log(f"[{name}] loaded {len(_sd)} pretrained SmilesDecoder tensors | {len(_res.missing_keys)} gated cross-attention tensors (x_gate=0.25)")

    if cfg.init_ckpt_path and Path(cfg.init_ckpt_path).exists():
        s2s_init_pt = Path(cfg.init_ckpt_path)
        init_ckpt = torch.load(s2s_init_pt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(init_ckpt["state_dict"], strict=False)
        if cfg.epochs == 0 and "scaler" in init_ckpt:
            sc_d = init_ckpt["scaler"]
            feature_scaler = RobustFeatureScaler(sc_d["median"], sc_d["scale"], sc_d.get("clip", cfg.robust_clip))
            val_dataset.scaler = feature_scaler
            with torch.no_grad():
                raw_model.feat_median.copy_(torch.from_numpy(feature_scaler.median).to(device))
                raw_model.feat_scale.copy_(torch.from_numpy(feature_scaler.scale).to(device))
        else:
            with torch.no_grad():
                raw_model.feat_median.copy_(torch.from_numpy(feature_scaler.median).to(device))
                raw_model.feat_scale.copy_(torch.from_numpy(feature_scaler.scale).to(device))
        log(f"[{name}] initialized SpectralSmilesTransformer from local checkpoint {s2s_init_pt}!")
    elif cfg.init_s2s_dataset:
        slug_safe = cfg.init_s2s_dataset.replace("/", "__")
        s2s_init_dir = Path("/content/ws/s2s_init") / slug_safe
        s2s_init_dir.mkdir(parents=True, exist_ok=True)
        s2s_init_pt = s2s_init_dir / "spec2smiles_model.pt"
        if not s2s_init_pt.exists():
            log(f"[{name}] downloading base S2S checkpoint from Kaggle dataset {cfg.init_s2s_dataset} -> {s2s_init_dir} ...")
            subprocess.run(
                ["kaggle", "datasets", "download", "-d", cfg.init_s2s_dataset, "-p", str(s2s_init_dir), "--unzip"],
                check=True,
            )
        init_ckpt = torch.load(s2s_init_pt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(init_ckpt["state_dict"], strict=False)
        with torch.no_grad():
            raw_model.feat_median.copy_(torch.from_numpy(feature_scaler.median).to(device))
            raw_model.feat_scale.copy_(torch.from_numpy(feature_scaler.scale).to(device))
        log(f"[{name}] initialized full SpectralSmilesTransformer from {cfg.init_s2s_dataset} and updated feat_median/feat_scale for Bayesian CE!")

    if cfg.interp_ckpt_path and Path(cfg.interp_ckpt_path).exists() and cfg.interp_alpha > 0.0:
        alpha = float(cfg.interp_alpha)
        other_ckpt = torch.load(Path(cfg.interp_ckpt_path), map_location="cpu", weights_only=False)
        other_sd = other_ckpt["state_dict"]
        with torch.no_grad():
            for k, p in raw_model.named_parameters():
                if k in other_sd and p.shape == other_sd[k].shape and p.is_floating_point():
                    p.copy_((1.0 - alpha) * p.detach().cpu() + alpha * other_sd[k].float())
        log(f"[{name}] interpolated weights with {cfg.interp_ckpt_path} (alpha={alpha:.2f})!")

    total_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    log(f"[{name}] total trainable parameters: {total_params:,}")

    _lm_lr = cfg.lr * (cfg.lm_lr_mult if LM_CKPT is not None else 1.0)
    _gate_lr = cfg.lr * cfg.gate_lr_mult
    _new_decay, _new_nodecay, _gate_params, _lm_decay, _lm_nodecay = [], [], [], [], []
    for n, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith(".x_gate") or n in ("layer_pair_scale", "int_key_scale"):
            _gate_params.append(p)
        elif n in _pretrained_dec_keys:
            (_lm_decay if p.dim() >= 2 else _lm_nodecay).append(p)
        else:
            (_new_decay if p.dim() >= 2 else _new_nodecay).append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": _new_decay, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
            {"params": _new_nodecay, "lr": cfg.lr, "weight_decay": 0.0},
            {"params": _gate_params, "lr": _gate_lr, "weight_decay": 0.0},
            {"params": _lm_decay, "lr": _lm_lr, "weight_decay": cfg.weight_decay},
            {"params": _lm_nodecay, "lr": _lm_lr, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=cfg.betas,
    )

    total_steps = max(1, len(train_loader) * cfg.epochs)
    warmup_steps = max(20, int(round(total_steps * cfg.warmup_ratio)))
    freeze_lm_steps = max(10, int(round(total_steps * cfg.freeze_lm_ratio))) if LM_CKPT is not None else 0
    min_lr_ratio = cfg.eta_min / max(cfg.lr, 1e-12)

    def _new_lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _lm_lr_lambda(step: int) -> float:
        if step < freeze_lm_steps:
            return 0.0
        s = step - freeze_lm_steps
        if s < warmup_steps:
            return float(s + 1) / float(max(1, warmup_steps))
        prog = min(1.0, float(s - warmup_steps) / float(max(1, total_steps - freeze_lm_steps - warmup_steps)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = LambdaLR(
        optimizer,
        lr_lambda=[_new_lr_lambda, _new_lr_lambda, _new_lr_lambda, _lm_lr_lambda, _lm_lr_lambda],
    )
    criterion = nn.CrossEntropyLoss(ignore_index=smiles_tokenizer.pad_idx, label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    log(f"[{name}] schedule: total_steps={total_steps:,}, warmup_steps={warmup_steps:,}, freeze_lm_steps={freeze_lm_steps:,}, "
        f"new_lr={cfg.lr:.2e}, gate_lr={_gate_lr:.2e}, lm_lr={_lm_lr:.2e}, label_smoothing={cfg.label_smoothing}")

    # 7. Step-0 Teacher-Forced Validation Check & Training Loop
    raw_model.eval()
    init_val_loss = 0.0
    n_init_val = min(20, len(val_loader))
    with torch.no_grad():
        for i_vb, val_batch in enumerate(val_loader):
            if i_vb >= n_init_val:
                break
            v_feats = val_batch["features"].to(device, non_blocking=True)
            v_mzs = val_batch["mzs"].to(device, non_blocking=True)
            v_ints = val_batch["intensities"].to(device, non_blocking=True)
            v_lens = val_batch["lengths"].to(device, non_blocking=True)
            v_dec = val_batch["decoder_input_ids"].to(device, non_blocking=True)
            v_tgt = val_batch["target_ids"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                v_logits = raw_model(v_feats, v_mzs, v_ints, v_lens, v_dec)
                v_loss = criterion(v_logits.float().reshape(-1, len(smiles_tokenizer)), v_tgt.reshape(-1))
            init_val_loss += v_loss.item()
    init_val_loss /= max(1, n_init_val)
    log(f"[{name}] Step 0 (pretrained init) val_loss={init_val_loss:.4f} (PPL {math.exp(min(init_val_loss, 20.0)):.2f})")

    best_val_loss = init_val_loss if cfg.epochs == 0 else float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    last_good_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    swa_state: Optional[Dict[str, torch.Tensor]] = None
    n_swa = 0
    history = [{"epoch": 0, "train_loss": round(init_val_loss, 5), "val_loss": round(init_val_loss, 5),
                "val_ppl": round(math.exp(min(init_val_loss, 20.0)), 3), "elapsed_s": 0.0}]
    t_train0 = time.time()
    ckpt_path = out_dir / "spec2smiles_model.pt"

    _formula_vec_cache: Dict[str, np.ndarray] = {}

    def _get_formula_vec(smi: str) -> np.ndarray:
        if smi not in _formula_vec_cache:
            vec = np.zeros(12, dtype=np.float32)
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    cnt: Dict[str, int] = {}
                    h_cnt = 0
                    for a in mol.GetAtoms():
                        sym = a.GetSymbol()
                        cnt[sym] = cnt.get(sym, 0) + 1
                        h_cnt += a.GetTotalNumHs()
                    c_c = cnt.get("C", 0)
                    n_c = cnt.get("N", 0)
                    o_c = cnt.get("O", 0)
                    p_c = cnt.get("P", 0)
                    s_c = cnt.get("S", 0)
                    f_c = cnt.get("F", 0)
                    cl_c = cnt.get("Cl", 0)
                    br_c = cnt.get("Br", 0)
                    i_c = cnt.get("I", 0)
                    hal = h_cnt + f_c + cl_c + br_c + i_c
                    dbe = max(0.0, c_c + 1.0 - 0.5 * hal + 0.5 * (n_c + p_c))
                    vec[:] = [
                        c_c / 30.0, h_cnt / 50.0, n_c / 10.0, o_c / 15.0,
                        p_c / 4.0, s_c / 4.0, f_c / 6.0, cl_c / 4.0,
                        br_c / 4.0, i_c / 4.0, dbe / 15.0, float(n_c % 2),
                    ]
            except Exception:
                pass
            _formula_vec_cache[smi] = vec
        return _formula_vec_cache[smi]

    def _model_cfg_dict():
        return {
            "in_features": cfg.in_features,
            "d_model": cfg.d_model,
            "nhead": cfg.nhead,
            "num_encoder_layers": cfg.num_encoder_layers,
            "num_decoder_layers": cfg.num_decoder_layers,
            "dim_feedforward": cfg.dim_feedforward,
            "ff_mult": cfg.ff_mult,
            "decoder_mlp": cfg.decoder_mlp,
            "decoder_pos": cfg.decoder_pos,
            "dropout": cfg.dropout,
            "max_smiles_len": cfg.max_smiles_len,
            "max_mz": cfg.max_mz,
            "min_wavelength_da": cfg.min_wavelength_da,
            "n_freqs": cfg.n_freqs,
            "n_pair_freqs": cfg.n_pair_freqs,
            "n_prec_tokens": raw_model.n_prec_tokens,
            "use_pairwise_encoder": cfg.use_pairwise_encoder,
            "use_phys_obs_encoder": cfg.use_phys_obs_encoder,
            "use_formula_aux_head": cfg.use_formula_aux_head,
            "max_peaks": cfg.max_peaks,
            "min_peak_rel_int": cfg.min_peak_rel_int,
            "min_keep_peaks": cfg.min_keep_peaks,
            "feature_idx": cfg.feature_idx,
            "robust_clip": cfg.robust_clip,
            "mass_tiers_da": list(cfg.mass_tiers_da),
            "lib_weight": cfg.lib_weight,
        }

    def _save_ckpt(state_dict_cpu: dict, metrics_dict: Optional[dict] = None):
        torch.save(
            {
                "format": "spec2smiles_v2",
                "state_dict": state_dict_cpu,
                "decoder_config": raw_model.dec_cfg.to_dict(),
                "model_config": _model_cfg_dict(),
                "scaler": {
                    "median": feature_scaler.median.tolist(),
                    "scale": feature_scaler.scale.tolist(),
                    "clip": feature_scaler.clip,
                },
                "token_to_id": smiles_tokenizer.token_to_id,
                "special_ids": {
                    "pad": smiles_tokenizer.pad_idx,
                    "bos": smiles_tokenizer.bos_idx,
                    "eos": smiles_tokenizer.eos_idx,
                    "unk": smiles_tokenizer.unk_idx,
                },
                "metrics": metrics_dict or {"best_val_loss": round(best_val_loss, 5)},
                "history": history,
            },
            ckpt_path,
        )

    _lm_all_params = _lm_decay + _lm_nodecay
    global_step = 0
    for epoch in range(1, cfg.epochs + 1):
        raw_model.train()
        running_train_loss = 0.0
        n_valid_steps = 0
        consec_spikes = 0
        t_ep = time.time()

        for step, batch in enumerate(train_loader):
            lm_active = (global_step >= freeze_lm_steps)
            for p in _lm_all_params:
                if p.requires_grad != lm_active:
                    p.requires_grad_(lm_active)
            global_step += 1

            features = batch["features"].to(device, non_blocking=True)
            mzs = batch["mzs"].to(device, non_blocking=True)
            ints = batch["intensities"].to(device, non_blocking=True)
            lengths = batch["lengths"].to(device, non_blocking=True)
            dec_in = batch["decoder_input_ids"].to(device, non_blocking=True)
            targets = batch["target_ids"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                if cfg.use_formula_aux_head:
                    logits, mem_out = raw_model(features, mzs, ints, lengths, dec_in, return_memory=True)
                    ce_loss = criterion(logits.float().reshape(-1, len(smiles_tokenizer)), targets.reshape(-1))
                    f_tgt_np = np.stack([_get_formula_vec(s) for s in batch["targets"]["normalized_smiles"]])
                    f_tgt = torch.from_numpy(f_tgt_np).to(device, non_blocking=True)
                    f_pred = raw_model.predict_formula(mem_out).float()
                    f_loss = F.smooth_l1_loss(f_pred, f_tgt, beta=0.05)
                    loss = ce_loss + cfg.formula_loss_weight * f_loss
                else:
                    logits = raw_model(features, mzs, ints, lengths, dec_in)
                    loss = criterion(logits.float().reshape(-1, len(smiles_tokenizer)), targets.reshape(-1))

            if (not torch.isfinite(loss)) or float(loss.item()) > 1.50:
                consec_spikes += 1
                log(f"[{name}] WARNING: skipping Ep {epoch} step {step + 1} with anomalous loss={float(loss.item()):.4f} (consec={consec_spikes})")
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if consec_spikes >= 3:
                    log(f"[{name}] ROLLBACK: restoring last_good_state and clearing AdamW moments after 3 consecutive high-loss batches")
                    raw_model.load_state_dict(last_good_state)
                    optimizer.state.clear()
                    consec_spikes = 0
                continue

            consec_spikes = 0
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in raw_model.parameters() if p.requires_grad],
                max_norm=cfg.max_grad_norm,
            )
            if not torch.isfinite(grad_norm):
                log(f"[{name}] WARNING: skipping Ep {epoch} step {step + 1} with non-finite grad_norm")
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                scheduler.step()
                continue

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            with torch.no_grad():
                for b_blk in raw_model.smiles_decoder.blocks:
                    b_blk.x_gate.clamp_(min=-2.0, max=2.0)

            running_train_loss += loss.item()
            n_valid_steps += 1
            if (step + 1) % cfg.log_interval == 0 or (step + 1) == len(train_loader):
                avg_loss = running_train_loss / max(1, n_valid_steps)
                if float(loss.item()) < 0.70:
                    last_good_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                ppl = math.exp(min(avg_loss, 20.0))
                cur_lr = optimizer.param_groups[0]["lr"]
                lm_lr_cur = optimizer.param_groups[3]["lr"] if lm_active else 0.0
                x_gates = [float(torch.tanh(b.x_gate).item()) for b in raw_model.smiles_decoder.blocks]
                g_mean = sum(abs(g) for g in x_gates) / max(len(x_gates), 1)
                log(f"[{name}] Ep {epoch:2d}/{cfg.epochs} | Step [{step + 1:4d}/{len(train_loader):4d}] | "
                    f"Loss {avg_loss:.4f} (PPL {ppl:5.2f}) | LR {cur_lr:.2e}/{lm_lr_cur:.2e} | "
                    f"|tanh(x_gate)| {g_mean:.3f} | gn {float(grad_norm):.2f} | {time.time() - t_ep:.1f}s")

        for p in _lm_all_params:
            p.requires_grad_(True)
        train_loss = running_train_loss / max(1, n_valid_steps)
        raw_model.eval()
        running_val_loss = 0.0
        running_shuf_loss = 0.0
        n_shuf_batches = 0
        with torch.no_grad():
            for i_vb, val_batch in enumerate(val_loader):
                v_feats = val_batch["features"].to(device, non_blocking=True)
                v_mzs = val_batch["mzs"].to(device, non_blocking=True)
                v_ints = val_batch["intensities"].to(device, non_blocking=True)
                v_lens = val_batch["lengths"].to(device, non_blocking=True)
                v_dec = val_batch["decoder_input_ids"].to(device, non_blocking=True)
                v_tgt = val_batch["target_ids"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    v_logits = raw_model(v_feats, v_mzs, v_ints, v_lens, v_dec)
                    v_loss = criterion(v_logits.float().reshape(-1, len(smiles_tokenizer)), v_tgt.reshape(-1))
                    if i_vb < 20 and v_feats.shape[0] > 1:
                        perm = torch.roll(torch.arange(v_feats.shape[0], device=device), shifts=1)
                        s_logits = raw_model(v_feats[perm], v_mzs[perm], v_ints[perm], v_lens[perm], v_dec)
                        s_loss = criterion(s_logits.float().reshape(-1, len(smiles_tokenizer)), v_tgt.reshape(-1))
                        running_shuf_loss += s_loss.item() - v_loss.item()
                        n_shuf_batches += 1
                running_val_loss += v_loss.item()

        val_loss = running_val_loss / max(1, len(val_loader))
        spec_mi = running_shuf_loss / max(1, n_shuf_batches)
        ep_rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_ppl": round(math.exp(min(val_loss, 20.0)), 3),
            "spec_mi_nats": round(spec_mi, 5),
            "elapsed_s": round(time.time() - t_train0, 1),
        }
        history.append(ep_rec)
        json.dump(history, open(out_dir / "progress.json", "w"), indent=2)
        log(f"[{name}] EPOCH {epoch}/{cfg.epochs} SUMMARY: train_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
            f"(PPL {ep_rec['val_ppl']:.2f}) | spec_MI={spec_mi:+.4f} nats")

        cur_cpu_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = cur_cpu_state
            last_good_state = best_state
            _save_ckpt(best_state)
            log(f"[{name}] saved new best checkpoint at Ep {epoch} (val_loss={best_val_loss:.4f}, spec_MI={spec_mi:+.4f})")
        elif best_state is not None and val_loss > best_val_loss + 0.15:
            log(f"[{name}] WARNING: val_loss={val_loss:.4f} spiked above best={best_val_loss:.4f}; restoring best_state")
            raw_model.load_state_dict(best_state)
            optimizer.state.clear()
            continue

        swa_eligible = (cfg.init_s2s_dataset is not None and cfg.epochs >= 2) or (cfg.epochs >= 4 and epoch >= max(3, cfg.epochs // 2))
        if swa_eligible and val_loss <= best_val_loss + 0.12:
            if swa_state is None:
                swa_state = {k: v.clone().float() if v.is_floating_point() else v.clone() for k, v in cur_cpu_state.items()}
                n_swa = 1
            else:
                n_swa += 1
                for k, v in cur_cpu_state.items():
                    if v.is_floating_point():
                        swa_state[k].add_((v.float() - swa_state[k]) / float(n_swa))
                    else:
                        swa_state[k] = v.clone()
            log(f"[{name}] added Ep {epoch} to SWA ensemble (n_swa={n_swa}, spec_MI={spec_mi:+.4f})")

    if best_state is not None:
        raw_model.load_state_dict(best_state)

    # 8. Competition MRR@25 Validation + 7-Level Chemical Accuracy Ladder on val_seen, val_novel, val_np
    LIB_INDEX = {}
    if cfg.lib_weight > 0.0:
        _lib_rows = np.flatnonzero(pd.notna(key_arr) & (np.asarray(train_lengths) > 0))
        LIB_INDEX = pd.Series(_lib_rows).groupby(key_arr[_lib_rows], sort=False).indices
    HELD_OUT_KEYS = frozenset(val_novel_keys) | frozenset(val_np_keys)
    SEEN_ROWS = set(val_seen_idx.tolist())

    def lib_sim_for_pool(pool, queries, exclude_rows=None, exclude_keys=None):
        if cfg.lib_weight <= 0.0 or not queries or not pool:
            return {}
        out = {}
        for ik, _ in sorted(pool.items(), key=lambda kv: -kv[1]["votes"])[:LIB_MAX_CANDS]:
            pos = LIB_INDEX.get(ik)
            if pos is None or (exclude_keys is not None and ik in exclude_keys):
                continue
            if len(pos) > LIB_ROWS_PER_CAND:
                pos = pos[np.linspace(0, len(pos) - 1, LIB_ROWS_PER_CAND).astype(np.int64)]
            best = 0.0
            for r in _lib_rows[pos]:
                if exclude_rows is not None and r in exclude_rows:
                    continue
                a = int(train_offsets[r])
                b = a + int(train_lengths[r])
                lm, lp = clean_peaks(train_mzs[a:b], train_ints[a:b])
                if len(lm) == 0:
                    continue
                for qm, qp in queries:
                    v = entropy_similarity(qm, qp, lm, lp, LIB_MZ_TOL)
                    if v > best:
                        best = v
            out[ik] = best
        return out

    def _chem_props(smi: str):
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return None
            mw = float(ExactMolWt(mol))
            form = rdMolDescriptors.CalcMolFormula(mol)
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            try:
                core = MurckoScaffold.GetScaffoldForMol(mol)
                scaf = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core), canonical=True) if core.GetNumAtoms() > 0 else ""
            except Exception:
                scaf = ""
            return mw, form, fp, scaf
        except Exception:
            return None

    def evaluate_set(set_name, rows, row_mols, lib_exclude_rows=None):
        rows, row_mols = np.asarray(rows), np.asarray(row_mols)
        mols = pd.unique(row_mols)
        torch.manual_seed(cfg.seed)
        truth = {}
        for r, m in zip(rows, row_mols):
            truth.setdefault(m, smiles_arr[r])
        tinfo = {m: parse_smiles_uncached(s) for m, s in truth.items()}
        tkey = {m: (tinfo[m][1] if tinfo[m] else m) for m in mols}
        eval_ds = MassSpecDataset(
            indices=rows, features=train_features_mmap, offsets=train_offsets, lengths=train_lengths,
            mzs=train_mzs, ints=train_ints, smiles_arr=None, max_peaks=cfg.max_peaks,
            min_peak_rel_int=cfg.min_peak_rel_int, min_keep_peaks=cfg.min_keep_peaks,
            feature_idx=cfg.feature_idx, scaler=feature_scaler, smi_variants=None,
            ce_override=train_ce_resolved,
        )
        loader = DataLoader(eval_ds, batch_size=cfg.gen_batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)
        t0 = time.time()
        neutral = neutral_mass_by_molecule(train_features_mmap, rows, row_mols)
        stage_cache_file = None
        if cfg.epochs == 0 and cfg.init_ckpt_path and not cfg.interp_ckpt_path:
            pool_cache_dir = out_dir.parent / "_pool_cache"
            pool_cache_dir.mkdir(parents=True, exist_ok=True)
            ckpt_tag = Path(cfg.init_ckpt_path).parent.name
            stage_cache_file = pool_cache_dir / (
                f"{ckpt_tag}_{set_name}_n{len(mols)}_s{cfg.num_samples_eval}"
                f"_mt{int(cfg.use_multi_temp_schedule)}_cd{int(cfg.use_consensus_decoding)}x{cfg.num_consensus_samples}"
                f"_tf{int(cfg.use_teacher_forced_rescoring)}k{cfg.tf_rescore_top_k}_seed{cfg.seed}.pkl"
            )
        if stage_cache_file is not None and stage_cache_file.exists():
            pools, n_s, n_v = copy.deepcopy(pickle.load(open(stage_cache_file, "rb")))
            log(f"  [{set_name:9s}] loaded cached stage pools ({stage_cache_file.name}) in {time.time() - t0:.2f}s")
        else:
            pools, n_s, n_v = generate_candidate_pools(raw_model, loader, row_mols, cfg.num_samples_eval, smiles_tokenizer, cfg, device, amp_dtype)
            if cfg.use_consensus_decoding:
                t_c = time.time()
                n_cs, n_cnew = augment_pools_with_consensus(raw_model, eval_ds, row_mols, pools, smiles_tokenizer, cfg, device, amp_dtype)
                log(f"  [{set_name:9s}] consensus decoding: {n_cs} sampled, {n_cnew} new unique candidates added in {time.time() - t_c:.1f}s")
            if cfg.use_teacher_forced_rescoring:
                t_tf = time.time()
                n_tfr = rescore_pools_teacher_forced(raw_model, eval_ds, row_mols, pools, neutral, smiles_tokenizer, cfg, device, amp_dtype)
                log(f"  [{set_name:9s}] teacher-forced rescoring: rescored {n_tfr} candidates across multi-spectra in {time.time() - t_tf:.1f}s")
            if stage_cache_file is not None:
                try:
                    pickle.dump((copy.deepcopy(pools), n_s, n_v), open(stage_cache_file, "wb"))
                except Exception:
                    pass
        if cfg.use_fragment_reranker:
            t_fr = time.time()
            n_frs = score_pools_fragments(
                pools, rows, row_mols, train_mzs, train_ints, train_offsets, train_lengths,
                train_features_mmap, adduct_arr, neutral, cfg,
            )
            orig_wf = cfg.frag_rerank_weight
            wf_sweep = {}
            for wf in (0.0, 0.08, 0.15, 0.25, 0.40):
                cfg.frag_rerank_weight = wf
                rr_w = []
                for m in mols:
                    rk_w = rank_pool(pools.get(m, {}), neutral.get(m), frozenset(), cfg)
                    hit_w = next((i + 1 for i, (_, ik, _) in enumerate(rk_w) if ik == tkey[m]), None)
                    rr_w.append(1.0 / hit_w if hit_w else 0.0)
                wf_sweep[wf] = round(float(np.mean(rr_w)), 5)
            cfg.frag_rerank_weight = orig_wf
            log(f"  [{set_name:9s}] in-silico bond-cleavage fragment scorer: scored {n_frs} cands in {time.time() - t_fr:.1f}s | w_frag sweep: {wf_sweep}")

        r_lib, r_plain, sol, sub = [], [], [], []
        n_in_pool = 0
        mass50_hits, mass5_hits, form1_hits, form_pool_hits, tan1_vals, scaf1_hits = [], [], [], [], [], []
        for m in mols:
            pool = pools.get(m, {})
            ls = {}
            if cfg.lib_weight > 0.0:
                q = query_spectra(train_mzs, train_ints, train_offsets, train_lengths, rows[row_mols == m])
                ls = lib_sim_for_pool(pool, q, exclude_rows=lib_exclude_rows, exclude_keys=HELD_OUT_KEYS)
            ranked = rank_pool(pool, neutral.get(m), frozenset(), cfg, lib_sim=ls) or [("C", "", "placeholder")]
            plain = rank_pool(pool, neutral.get(m), frozenset(), cfg) or [("C", "", "placeholder")]
            n_in_pool += int(tkey[m] in pool)
            r_lib.append(next((i + 1 for i, (_, ik, _) in enumerate(ranked) if ik == tkey[m]), None))
            r_plain.append(next((i + 1 for i, (_, ik, _) in enumerate(plain) if ik == tkey[m]), None))
            sol.append({"molecule_id": m, "smiles": truth[m]})
            sub.append({"molecule_id": m, "smiles": ";".join(s for s, _, _ in ranked)})

            tp = _chem_props(truth[m])
            if tp is not None:
                t_mw, t_form, t_fp, t_scaf = tp
                p1 = _chem_props(ranked[0][0]) if ranked else None
                if p1 is not None:
                    p_mw, p_form, p_fp, p_scaf = p1
                    mass50_hits.append(abs(p_mw - t_mw) <= 0.050)
                    mass5_hits.append(abs(p_mw - t_mw) <= 0.005)
                    form1_hits.append(p_form == t_form)
                    tan1_vals.append(float(DataStructs.TanimotoSimilarity(t_fp, p_fp)))
                    scaf1_hits.append(bool(t_scaf and p_scaf == t_scaf))
                else:
                    mass50_hits.append(False)
                    mass5_hits.append(False)
                    form1_hits.append(False)
                    tan1_vals.append(0.0)
                    scaf1_hits.append(False)
                f_any = False
                for csmi, _, _ in ranked[:25]:
                    cp = _chem_props(csmi)
                    if cp is not None and cp[1] == t_form:
                        f_any = True
                        break
                form_pool_hits.append(f_any)

        mrr = compute_casmi_mrr_exact(pd.DataFrame(sol), pd.DataFrame(sub))
        plain_mrr = float(np.mean([1.0 / r if r else 0.0 for r in r_plain]))
        hit1 = 100.0 * np.mean([r is not None and r <= 1 for r in r_lib])
        hit25 = 100.0 * np.mean([r is not None and r <= 25 for r in r_lib])
        val_rate = 100.0 * n_v / max(n_s, 1)
        m50 = 100.0 * np.mean(mass50_hits) if mass50_hits else 0.0
        m5 = 100.0 * np.mean(mass5_hits) if mass5_hits else 0.0
        f1 = 100.0 * np.mean(form1_hits) if form1_hits else 0.0
        fp_pct = 100.0 * np.mean(form_pool_hits) if form_pool_hits else 0.0
        tan1 = float(np.mean(tan1_vals)) if tan1_vals else 0.0
        scaf1 = 100.0 * np.mean(scaf1_hits) if scaf1_hits else 0.0
        log(f"  [{set_name:9s}] n={len(mols):4d} | MRR@25 {mrr:.4f} | Hit@1 {hit1:5.1f}% Hit@25 {hit25:5.1f}% | "
            f"Mass50mDa {m50:5.1f}% Mass5mDa {m5:5.1f}% | Form@1 {f1:5.1f}% (Pool {fp_pct:5.1f}%) | "
            f"Tan@1 {tan1:.3f} Scaf@1 {scaf1:4.1f}% | val {val_rate:4.1f}% | {time.time() - t0:.1f}s")
        return {
            "mrr": round(mrr, 5),
            "plain_mrr": round(plain_mrr, 5),
            "truth_in_pool_pct": round(100.0 * n_in_pool / max(len(mols), 1), 2),
            "hit1_pct": round(hit1, 2),
            "hit25_pct": round(hit25, 2),
            "mass_50mDa_pct": round(m50, 2),
            "mass_5mDa_pct": round(m5, 2),
            "formula_top1_pct": round(f1, 2),
            "formula_pool_pct": round(fp_pct, 2),
            "tanimoto_top1": round(tan1, 4),
            "scaffold_top1_pct": round(scaf1, 2),
            "validity_pct": round(val_rate, 2),
            "n_molecules": int(len(mols)),
        }

    log(f"[{name}] evaluating official CASMI MRR@25 + 7-level ladder on val_seen, val_novel, val_np (best_val_loss ckpt) ...")
    val_seen_res = evaluate_set("val_seen", val_seen_idx, key_arr[val_seen_idx], lib_exclude_rows=SEEN_ROWS)
    val_novel_res = evaluate_set("val_novel", eval_novel_rows, key_arr[eval_novel_rows])
    val_np_res = evaluate_set("val_np", eval_np_rows, key_arr[eval_np_rows])
    selected_ckpt_tag = "best_val_loss"

    if swa_state is not None and n_swa >= 2:
        log(f"[{name}] evaluating SWA ensemble (n_swa={n_swa} late epochs) on val_novel and val_np ...")
        raw_model.load_state_dict(swa_state)
        swa_novel_res = evaluate_set("swa_novel", eval_novel_rows, key_arr[eval_novel_rows])
        swa_np_res = evaluate_set("swa_np", eval_np_rows, key_arr[eval_np_rows])
        base_score = 0.5 * val_novel_res["mrr"] + 0.5 * val_np_res["mrr"]
        swa_score = 0.5 * swa_novel_res["mrr"] + 0.5 * swa_np_res["mrr"]
        log(f"[{name}] SWA vs best_val_loss: SWA={swa_score:.4f} (novel={swa_novel_res['mrr']:.4f}, np={swa_np_res['mrr']:.4f}) "
            f"vs best_val={base_score:.4f} (novel={val_novel_res['mrr']:.4f}, np={val_np_res['mrr']:.4f})")
        if swa_score > base_score:
            log(f"[{name}] -> SWA ensemble won (+{swa_score - base_score:.4f} MRR)! Evaluating val_seen with SWA and promoting SWA to final checkpoint.")
            val_seen_res = evaluate_set("val_seen", val_seen_idx, key_arr[val_seen_idx], lib_exclude_rows=SEEN_ROWS)
            val_novel_res = swa_novel_res
            val_np_res = swa_np_res
            best_state = swa_state
            selected_ckpt_tag = f"swa_{n_swa}ep"
        else:
            log(f"[{name}] -> best_val_loss checkpoint retained.")
            raw_model.load_state_dict(best_state)

    # 9. Save spec2smiles_model.pt + metrics.json
    mean_val_mrr = round((val_np_res["mrr"] + val_novel_res["mrr"] + val_seen_res["mrr"]) / 3.0, 5)
    metrics = {
        "name": name,
        "selected_ckpt": selected_ckpt_tag,
        "best_val_loss": round(best_val_loss, 5),
        "mean_val_mrr": mean_val_mrr,
        "val_np_mrr": val_np_res["mrr"],
        "val_novel_mrr": val_novel_res["mrr"],
        "val_seen_mrr": val_seen_res["mrr"],
        "lb_mix_mrr": round(0.15 * val_seen_res["mrr"] + 0.85 * val_novel_res["mrr"], 5),
        "val_np": val_np_res,
        "val_novel": val_novel_res,
        "val_seen": val_seen_res,
        "total_params": total_params,
        "train_rows": int(len(train_fit_idx)),
        "history": history,
        "config": asdict(cfg),
    }

    ckpt_path = out_dir / "spec2smiles_model.pt"
    if bool(run_spec.get("save_ckpt", cfg.epochs > 0)) or bool(run_spec.get("download_ckpt", False)):
        torch.save(
            {
                "format": "spec2smiles_v2",
                "state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                "decoder_config": raw_model.dec_cfg.to_dict(),
                "model_config": _model_cfg_dict(),
                "scaler": {
                    "median": feature_scaler.median.tolist(),
                    "scale": feature_scaler.scale.tolist(),
                    "clip": feature_scaler.clip,
                },
                "token_to_id": smiles_tokenizer.token_to_id,
                "special_ids": {
                    "pad": smiles_tokenizer.pad_idx,
                    "bos": smiles_tokenizer.bos_idx,
                    "eos": smiles_tokenizer.eos_idx,
                    "unk": smiles_tokenizer.unk_idx,
                },
                "metrics": {k: v for k, v in metrics.items() if k != "history"},
                "history": history,
            },
            ckpt_path,
        )
        log(f"[{name}] saved {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")
    metrics_path = out_dir / "metrics.json"
    json.dump(metrics, open(metrics_path, "w"), indent=2)

    # 10. Optional Test Inference & Submission Verification
    if cfg.run_test_inference:
        test_ds = MassSpecDataset(
            indices=None, features=test_features_mmap, offsets=test_offsets, lengths=test_lengths,
            mzs=test_mzs, ints=test_ints, smiles_arr=None, max_peaks=cfg.max_peaks,
            min_peak_rel_int=cfg.min_peak_rel_int, min_keep_peaks=cfg.min_keep_peaks,
            feature_idx=cfg.feature_idx, scaler=feature_scaler, smi_variants=None,
            ce_override=test_ce_resolved,
        )
        test_gen_bs = max(1, cfg.gen_batch_size * cfg.num_samples_eval // cfg.num_samples_infer)
        test_loader = DataLoader(test_ds, batch_size=test_gen_bs, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)
        test_row_ids = df_test_meta["molecule_id"].astype(str).to_numpy()
        log(f"[{name}] running test inference ({cfg.num_samples_infer} samples x {len(test_ds):,} test spectra) ...")
        test_pools, n_ts, n_tv = generate_candidate_pools(raw_model, test_loader, test_row_ids, cfg.num_samples_infer, smiles_tokenizer, cfg, device, amp_dtype)
        test_neutral = neutral_mass_by_molecule(test_features_mmap, np.arange(len(df_test_meta)), test_row_ids)
        if cfg.use_consensus_decoding:
            augment_pools_with_consensus(raw_model, test_ds, test_row_ids, test_pools, smiles_tokenizer, cfg, device, amp_dtype)
        if cfg.use_teacher_forced_rescoring:
            rescore_pools_teacher_forced(raw_model, test_ds, test_row_ids, test_pools, test_neutral, smiles_tokenizer, cfg, device, amp_dtype)
        if cfg.use_fragment_reranker:
            score_pools_fragments(
                test_pools, np.arange(len(df_test_meta)), test_row_ids, test_mzs, test_ints,
                test_offsets, test_lengths, test_features_mmap, test_adduct_arr, test_neutral, cfg,
            )
        samp = pd.read_csv(data_dir / "sample_submission.csv")
        rows = []
        for mid in pd.unique(test_row_ids):
            _pool = test_pools.get(mid, {})
            _lsim = {}
            if cfg.lib_weight > 0.0:
                _lsim = lib_sim_for_pool(_pool, query_spectra(test_mzs, test_ints, test_offsets, test_lengths, np.flatnonzero(test_row_ids == mid)))
            ranked = rank_pool(_pool, test_neutral.get(mid), frozenset(), cfg, lib_sim=_lsim) or [("C", "", "placeholder")]
            rows.append((mid, ";".join(s for s, _, _ in ranked)))
        sub = samp[["molecule_id"]].merge(pd.DataFrame(rows, columns=["molecule_id", "smiles"]), on="molecule_id", how="left")
        sub["smiles"] = sub["smiles"].fillna("C")
        assert len(sub) == len(samp) and sub["molecule_id"].is_unique and sub["smiles"].notna().all()
        sub.to_csv(out_dir / "submission.csv", index=False)
        log(f"[{name}] saved {out_dir / 'submission.csv'} ({len(sub):,} rows, test validity {100.0 * n_tv / max(n_ts, 1):.1f}%)")

    # 11. Push checkpoint to Kaggle Dataset directly from Colab
    if cfg.push_kaggle_dataset and cfg.kaggle_dataset:
        try:
            push_to_kaggle_dataset(ckpt_path, metrics_path, cfg.kaggle_dataset, name, val_np_res["mrr"])
        except Exception as e:
            log(f"[{name}] warning: push_to_kaggle_dataset failed: {e!r}")

    gate = run_spec.get("sanity_gate") or {}
    if gate:
        max_vl = float(gate.get("max_val_loss", 1e9))
        min_val_pct = float(gate.get("min_validity_pct", 0.0))
        val_pct = float(val_np_res.get("validity_pct", 0.0))
        if best_val_loss > max_vl or val_pct < min_val_pct:
            raise RuntimeError(
                f"[{name}] SANITY GATE FAILED: best_val_loss={best_val_loss:.4f} (max={max_vl}), "
                f"val_np validity={val_pct:.1f}% (min={min_val_pct}%)"
            )
        log(f"[{name}] SANITY GATE PASSED: best_val_loss={best_val_loss:.4f} <= {max_vl}, val_np validity={val_pct:.1f}% >= {min_val_pct}%")

    (out_dir / "DONE").write_text("ok")
    log(f"[{name}] DONE | val_np MRR={val_np_res['mrr']:.4f} | val_novel MRR={val_novel_res['mrr']:.4f} | val_seen MRR={val_seen_res['mrr']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--lm", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    plan = json.load(open(a.plan))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for run in plan["runs"]:
        d = out / run["name"]
        if (d / "DONE").exists():
            log(f"[{run['name']}] already DONE - skipping")
            continue
        d.mkdir(parents=True, exist_ok=True)
        run_experiment(run, Path(a.data), Path(a.lm), d)
        torch.cuda.empty_cache()
    (out / "ALL_DONE").write_text("ok")
    log("ALL S2S RUNS DONE")


if __name__ == "__main__":
    main()

