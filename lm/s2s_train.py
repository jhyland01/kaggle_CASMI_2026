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
from numba import njit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
try:
    from scipy.stats import wasserstein_distance
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit
except Exception:
    wasserstein_distance = None
    HistGradientBoostingRegressor = None
    GroupKFold = None
    GroupShuffleSplit = None
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import DecoderConfig, SmilesDecoder  # noqa: E402
from s2s_prep import featurize_parquet  # noqa: E402

RDLogger.DisableLog("rdApp.*")
if Path("/root/.kaggle/access_token").exists():
    os.environ["KAGGLE_API_TOKEN"] = Path("/root/.kaggle/access_token").read_text().strip()


def _ensure_fpnet_dataset_file(path_str: Optional[str], dataset_slug: str = "johnnyhyland/casmi-2026-substructure-fpnet") -> Optional[Path]:
    if not path_str:
        return None
    p = Path(path_str)
    if p.exists():
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", dataset_slug, "-f", p.name, "-p", str(p.parent), "--unzip", "--force"],
        check=True,
    )
    return p if p.exists() else None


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
    init_s2s_filename: str = "spec2smiles_model.pt"
    init_ckpt_path: Optional[str] = None
    interp_ckpt_path: Optional[str] = None
    interp_alpha: float = 0.0
    use_dual_policy: bool = False
    aux_s2s_filename: str = "spec2smiles_v4_sft.pt"
    dual_policy_alpha: float = 0.55
    use_tri_policy: bool = False
    aux_s2s_filenames: tuple = ("spec2smiles_v6_synth_rlvr.pt", "spec2smiles_v4_sft.pt")
    aux_num_samples_eval: tuple = (48, 48)
    aux_consensus_samples: tuple = (16, 16)
    aux_num_samples_infer: tuple = (64, 48)
    tri_policy_weights: tuple = (0.50, 0.30, 0.20)
    pol_agree_bonus: float = 0.08
    use_stage3_synth_ms2: bool = False
    synth_sft_steps: int = 120
    synth_batch_size: int = 64
    synth_lr: float = 6e-6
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
    frag_mode: str = "v1"
    frag_v2_w1: float = 1.0
    frag_v2_w2: float = 0.6
    frag_v2_tol_da: float = 0.005
    use_mbr_lm_reranker: bool = False
    lm_prior_weight: float = 0.35
    lm_min_tok_weight: float = 0.12
    mbr_tan_weight: float = 0.28
    mbr_scaf_weight: float = 0.14
    use_substructure_fp_reranker: bool = False
    init_fpnet_path: Optional[str] = None
    fp_head_epochs: int = 4
    fp_head_batch_size: int = 256
    fp_head_lr: float = 5e-4
    fp_enc_lr: float = 6e-5
    fp_rerank_weight: float = 0.25
    fp_mode: str = "fp_unc_gated"
    use_mass_delta_repair: bool = False
    repair_mode: str = "unified_prom_v0.30_p0.25"
    repair_sup_weight: float = 0.02
    repair_penalty: float = 0.25
    repair_parent_weight: float = 0.35
    repair_fp_weight: float = 0.45
    repair_frag_weight: float = 0.35
    repair_promote_thresh: float = 0.30
    use_c2ms_reranker: bool = False
    init_c2ms_path: Optional[str] = None
    c2ms_rerank_weight: float = 3.25
    repair_c2ms_weight: float = 0.25
    cycle_promote_margin: float = 99.0
    use_foam_opt: bool = False
    foam_max_gen: int = 2
    foam_min_tf_lp: float = -13.0
    foam_min_lm_rel: float = -0.60
    foam_min_norm_sa: float = 0.62
    foam_max_k: int = 6
    foam_penalty: float = 0.15
    foam_lp_weight: float = 0.08
    foam_allow_r1_dir_tf_p: float = 0.020
    foam_tf_rescore_top_k: int = 12
    use_merged_spec_s2s: bool = False
    use_encoder_unfreeze_sft: bool = False
    unfreeze_top_enc_layers: int = 2
    unfreeze_steps: int = 240
    unfreeze_batch_size: int = 64
    unfreeze_enc_lr: float = 1.5e-5
    unfreeze_dec_lr: float = 2.0e-5
    unfreeze_kl_weight: float = 0.25
    unfreeze_wise_alpha: float = 0.65
    merged_spec_samples_eval: int = 16
    aux_merged_spec_samples: tuple = (12, 12)
    merged_spec_tf_weight: float = 0.25
    merged_spec_vote_weight: float = 0.25
    use_rlvr_grpo: bool = False
    rlvr_steps: int = 200
    rlvr_batch_size: int = 32
    rlvr_group_size: int = 8
    rlvr_lr: float = 1.2e-5
    rlvr_kl_beta: float = 0.04
    rlvr_sft_weight: float = 0.25
    rlvr_ema_decay: float = 0.985
    rlvr_max_gen_len: int = 80
    rlvr_use_physics_fp_reward: bool = False
    rlvr_frag_weight: float = 0.55
    rlvr_frag_iso_weight: float = 0.45
    rlvr_fp6311_weight: float = 0.55
    rlvr_merged_spec_frac: float = 0.30
    rlvr_wise_alpha: float = 0.65
    rlvr_use_score_centering: bool = False
    rlvr_is_clip_min: float = 0.25
    rlvr_is_clip_max: float = 5.0
    rlvr_inner_epochs: int = 1
    rlvr_anchor_temp: float = 0.45
    rlvr_use_c2ms_reward: bool = False
    rlvr_c2ms_weight: float = 0.85
    rlvr_c2ms_iso_weight: float = 0.90
    rlvr_c2ms_nohalluc_weight: float = 0.25
    rlvr_unfreeze_top_enc_layers: int = 0
    rlvr_enc_lr_mult: float = 0.35
    rlvr_marlin_peak_dropout_p: float = 0.0
    rlvr_marlin_peak_drop_max: float = 0.25
    use_phys_obs_encoder: bool = False
    use_formula_aux_head: bool = False
    formula_loss_weight: float = 0.08
    encoder_arch: str = "pairwise_v1"
    d_edge: int = 48
    n_tri_peaks: int = 32
    sft_homog_multi_ce_prob: float = 0.0
    sft_marlin_peak_dropout_p: float = 0.0
    save_fp16_ckpt: bool = False
    grad_accum_steps: int = 1

    def __post_init__(self):
        self.drop_feature_cols = tuple(self.drop_feature_cols)
        self.betas = tuple(self.betas)
        self.mass_tiers_da = tuple(self.mass_tiers_da)
        self.aux_s2s_filenames = tuple(self.aux_s2s_filenames)
        self.aux_num_samples_eval = tuple(int(x) for x in self.aux_num_samples_eval)
        self.aux_consensus_samples = tuple(int(x) for x in self.aux_consensus_samples)
        self.aux_merged_spec_samples = tuple(int(x) for x in self.aux_merged_spec_samples)
        self.aux_num_samples_infer = tuple(int(x) for x in self.aux_num_samples_infer)
        self.tri_policy_weights = tuple(float(x) for x in self.tri_policy_weights)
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
        homog_partner_map: Optional[Dict[int, tuple]] = None,
        homog_multi_ce_prob: float = 0.0,
        sft_marlin_peak_dropout_p: float = 0.0,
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
        self.homog_partner_map = homog_partner_map
        self.homog_multi_ce_prob = float(homog_multi_ce_prob)
        self.sft_marlin_peak_dropout_p = float(sft_marlin_peak_dropout_p)

    def __len__(self) -> int:
        return len(self.indices) if self.indices is not None else len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        actual_idx = int(self.indices[idx]) if self.indices is not None else idx
        raw_f = np.nan_to_num(np.asarray(self.features[actual_idx], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if self.ce_override is not None:
            raw_f[2] = float(self.ce_override[actual_idx])

        did_merge = False
        if (
            self.homog_multi_ce_prob > 0.0
            and self.homog_partner_map is not None
            and actual_idx in self.homog_partner_map
            and random.random() < self.homog_multi_ce_prob
        ):
            partners = self.homog_partner_map[actual_idx]
            if partners:
                n_pick = 1 if len(partners) == 1 else random.randint(1, min(3, len(partners)))
                chosen = random.sample(partners, n_pick)
                mzs_g, ints_g, rfs_g = [], [], []
                for r_i in (actual_idx,) + tuple(chosen):
                    a_i = int(self.offsets[r_i])
                    k_i = int(self.lengths[r_i])
                    if k_i <= 0:
                        continue
                    mzs_g.append(self.mzs[a_i:a_i + k_i])
                    ints_g.append(self.ints[a_i:a_i + k_i])
                    rf_i = np.nan_to_num(np.asarray(self.features[r_i], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                    if self.ce_override is not None:
                        rf_i[2] = float(self.ce_override[r_i])
                    rfs_g.append(rf_i)
                if len(mzs_g) >= 2:
                    m_mer, i_mer = merge_molecule_peaks(
                        mzs_g, ints_g, merge_tol_da=0.005,
                        max_peaks=self.max_peaks or 128, min_rel_int=self.min_peak_rel_int,
                    )
                    if len(m_mer) >= 4:
                        raw_f = np.mean(np.stack(rfs_g, axis=0), axis=0).astype(np.float32)
                        mz_slice = m_mer
                        int_slice = i_mer
                        k = len(mz_slice)
                        did_merge = True

        feat = raw_f[self.feature_idx]
        if self.scaler is not None:
            feat = self.scaler.transform(feat)

        if not did_merge:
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

        if self.sft_marlin_peak_dropout_p > 0.0 and k > 10 and random.random() < self.sft_marlin_peak_dropout_p:
            imax = float(int_slice.max())
            if imax > 0.0:
                rel_it = int_slice / imax
                rho = random.uniform(0.06, 0.20)
                drop_p = np.where(rel_it >= 0.35, 0.0, rho * (1.20 - np.sqrt(np.clip(rel_it, 0.0, 1.0))))
                keep_m = np.random.random(k) >= drop_p
                if int(keep_m.sum()) >= 8:
                    jitter = np.exp(np.random.normal(0.0, 0.05, size=int(keep_m.sum()))).astype(np.float32)
                    mz_slice = mz_slice[keep_m]
                    int_slice = int_slice[keep_m] * jitter
                    jmax = float(int_slice.max())
                    if jmax > 0.0:
                        int_slice = int_slice / jmax
                    k = len(mz_slice)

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

CHEM_WAVELENGTHS_V3_DA = (
    1.00335484,   # 13C - 12C isotope step
    1.00782503,   # H
    2.01565006,   # H2 (DBE unsaturation step)
    14.01565006,  # CH2 (homologous series)
    15.02347510,  # CH3 radical
    15.99491462,  # O
    17.02654910,  # NH3
    18.01056468,  # H2O
    26.01565006,  # C2H2
    27.99491462,  # CO
    28.03130013,  # C2H4
    29.02654910,  # CH2NH
    32.02621475,  # CH3OH
    33.98772106,  # H2S
    42.01056468,  # C2H2O (ketene)
    43.98982924,  # CO2
    46.00547930,  # HCOOH
    60.02112937,  # CH3COOH
)


class SplitMassDefectFourierV3(nn.Module):
    """DreaMS Split Coarse-Nominal / Sub-mDa Mass-Defect Fourier + 18 Exact Chemical Harmonics + Continuous KMD."""

    def __init__(self, n_low: int = 32, n_high: int = 24, max_mz: float = 2000.0):
        super().__init__()
        self.max_mz = float(max_mz)
        low_wl = torch.exp(torch.linspace(math.log(max_mz), math.log(1.0), n_low))
        high_wl = torch.exp(torch.linspace(math.log(1.0), math.log(1e-4), n_high))
        chem_wl = torch.tensor(CHEM_WAVELENGTHS_V3_DA, dtype=torch.float32)
        self.register_buffer("low_inv_wl", (2.0 * math.pi) / low_wl)
        self.register_buffer("high_inv_wl", (2.0 * math.pi) / high_wl)
        self.register_buffer("chem_wl", chem_wl)
        self.register_buffer("chem_inv_wl", (2.0 * math.pi) / chem_wl)
        self.out_dim = 2 * n_low + 2 * n_high + 2 * len(CHEM_WAVELENGTHS_V3_DA) + 4

    def forward(self, mass: torch.Tensor) -> torch.Tensor:
        m = mass.float()
        md = m - torch.round(m)
        ang_low = m.unsqueeze(-1) * self.low_inv_wl
        ang_high = md.unsqueeze(-1) * self.high_inv_wl
        chem_rem = torch.remainder(torch.abs(m).unsqueeze(-1), self.chem_wl) * self.chem_inv_wl
        m_kch2 = m * (14.00000000 / 14.01565006)
        kmd_ch2 = m_kch2 - torch.round(m_kch2)
        m_ko = m * (16.00000000 / 15.99491462)
        kmd_o = m_ko - torch.round(m_ko)
        m_kh = m * (1.00000000 / 1.00782503)
        kmd_h = m_kh - torch.round(m_kh)
        return torch.cat([
            torch.sin(ang_low), torch.cos(ang_low),
            0.6 * torch.sin(ang_high), 0.6 * torch.cos(ang_high),
            0.5 * torch.sin(chem_rem), 0.5 * torch.cos(chem_rem),
            torch.stack([md, kmd_ch2, kmd_o, kmd_h], dim=-1),
        ], dim=-1)


class GyroContinuousMzRoPE(nn.Module):
    """GyroNovo (arXiv:2609.30542) Continuous-m/z Rotary Position Embedding:
    q_tilde_i = R(m_i) q_i, k_tilde_j = R(m_j) k_j => q_tilde_i^T k_tilde_j = q_i^T R(m_j - m_i) k_j."""

    def __init__(self, head_dim: int, max_mz: float = 2000.0):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for GyroContinuousMzRoPE"
        half = head_dim // 2
        chem = torch.tensor(CHEM_WAVELENGTHS_V3_DA, dtype=torch.float32)
        n_chem = min(len(CHEM_WAVELENGTHS_V3_DA), half // 2 + 2)
        n_log = half - n_chem
        log_wl = torch.exp(torch.linspace(math.log(max_mz), math.log(0.5), max(1, n_log)))
        wl = torch.cat([chem[:n_chem], log_wl[:n_log]], dim=0)
        self.register_buffer("inv_wl", (2.0 * math.pi) / wl)

    def get_cos_sin(self, mzs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        theta = mzs.float().unsqueeze(-1) * self.inv_wl
        return torch.cos(theta).unsqueeze(1), torch.sin(theta).unsqueeze(1)

    @staticmethod
    def apply_rotary(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c = cos.to(q.dtype)
        s = sin.to(q.dtype)
        q1, q2 = q[..., 0::2], q[..., 1::2]
        k1, k2 = k[..., 0::2], k[..., 1::2]
        q_rot = torch.stack([q1 * c - q2 * s, q1 * s + q2 * c], dim=-1).flatten(-2)
        k_rot = torch.stack([k1 * c - k2 * s, k1 * s + k2 * c], dim=-1).flatten(-2)
        return q_rot, k_rot


class GyroThreeBodyCascadeUpdater(nn.Module):
    """MBGen (arXiv:2602.01643) Permutation-Equivariant 3-Body Fragmentation-Cascade Triangle Gating.
    Selects the 4 precursor tokens + top-(K_tri - 4) highest-intensity valid peaks via deterministic
    physical priority, updates pairwise edges via 3-body axial attention (m_i -> m_k -> m_j), and
    scatters updates back into E without batch-padding leakage or peak-order dependence."""

    def __init__(self, d_edge: int, n_tri_peaks: int = 32, dropout: float = 0.05):
        super().__init__()
        self.d_edge = d_edge
        self.n_tri = int(n_tri_peaks)
        self.norm = nn.LayerNorm(d_edge)
        self.q_proj = nn.Linear(d_edge, d_edge, bias=False)
        self.k_proj = nn.Linear(d_edge, d_edge, bias=False)
        self.v_proj = nn.Linear(d_edge, d_edge, bias=False)
        self.b_proj = nn.Linear(d_edge, 1, bias=False)
        self.g_mid = nn.Linear(d_edge, d_edge)
        self.out_gate = nn.Linear(d_edge, d_edge)
        self.out_proj = nn.Linear(d_edge, d_edge)
        self.drop = nn.Dropout(dropout)

    def forward(self, E: torch.Tensor, prio: torch.Tensor, src_key_padding_mask: torch.Tensor) -> torch.Tensor:
        B, S, _, D_e = E.shape
        T = min(S, self.n_tri)
        if T < 3:
            return E
        _, top_idx = torch.topk(prio, k=T, dim=1, largest=True, sorted=True)  # (B, T)
        v_tri = (~torch.gather(src_key_padding_mask, 1, top_idx)).to(E.dtype)  # (B, T)

        idx_i = top_idx.unsqueeze(2)
        idx_j = top_idx.unsqueeze(1)
        pair_idx = (idx_i * S + idx_j).reshape(B, T * T, 1).expand(-1, -1, D_e)
        E_flat = E.reshape(B, S * S, D_e)
        sub = torch.gather(E_flat, 1, pair_idx).view(B, T, T, D_e)

        h = self.norm(sub)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h) * torch.sigmoid(self.g_mid(h))
        b = self.b_proj(h).squeeze(-1)

        # logits[b, i, j, c] = (q_{ij} . k_{jc}) / sqrt(D_e) + b_{ic}
        logits = torch.einsum("bijd,bjcd->bijc", q, k) * (D_e ** -0.5) + b.unsqueeze(2)
        k_mask = (v_tri > 0.5).view(B, 1, 1, T)
        logits = logits.float().masked_fill(~k_mask, -1e9)
        attn = torch.softmax(logits, dim=-1).to(E.dtype)
        attn = attn * v_tri.view(B, 1, 1, T)

        z = torch.einsum("bijc,bjcd->bijd", attn, v)
        delta = torch.sigmoid(self.out_gate(h)) * self.drop(self.out_proj(z))
        if delta.dtype == torch.float16:
            delta = delta.float().clamp(-1e4, 1e4).to(E.dtype)
        pair_valid = (v_tri.unsqueeze(2) * v_tri.unsqueeze(1)).unsqueeze(-1)
        delta = delta * pair_valid

        E_out = E_flat.scatter_add(1, pair_idx, delta.reshape(B, T * T, D_e)).view(B, S, S, D_e)
        return E_out


class GyroCascadeEncoderLayer(nn.Module):
    """Peak-Spacing & Peak-Ratio Spectral Attention Layer (Phase 15 exp25 Backbone-3):
      - Continuous-m/z RoPE on Q, K (`GyroNovo`)
      - Signed Directional Spacing + Pairwise Log-Intensity Ratio Attention Logit Bias
      - Factored Edge-Value Message Update: y_i = sum_j alpha_ij v_j + g_h * (sum_j alpha_ij E_ij) W_EV"""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, d_edge: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.d_edge = d_edge
        self.dropout_p = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.edge_attn_proj = nn.Sequential(
            nn.Linear(d_edge, d_edge),
            nn.GELU(),
            nn.Linear(d_edge, nhead),
        )
        self.edge_val_weight = nn.Parameter(torch.randn(nhead, d_edge, self.head_dim) * 0.015)
        self.edge_val_gate = nn.Parameter(torch.full((1, nhead, 1, 1), 0.50))
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.drop2 = nn.Dropout(dropout)
        self.drop_ff = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        E: torch.Tensor,
        cos_m: torch.Tensor,
        sin_m: torch.Tensor,
        pad_bias: torch.Tensor,
    ) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(B, S, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = GyroContinuousMzRoPE.apply_rotary(q, k, cos_m, sin_m)

        edge_bias = (4.0 * torch.tanh(self.edge_attn_proj(E).float())).permute(0, 3, 1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)).float() * (self.head_dim ** -0.5) + edge_bias + pad_bias
        probs = torch.softmax(scores, dim=-1).to(q.dtype)
        if self.training and self.dropout_p > 0.0:
            probs = F.dropout(probs, p=self.dropout_p)

        y_node = torch.matmul(probs, v)
        e_agg = torch.einsum("bhij,bijd->bhid", probs, E.to(q.dtype))
        y_edge = torch.einsum("bhid,hde->bhie", e_agg, self.edge_val_weight.to(q.dtype))
        y = y_node + torch.tanh(self.edge_val_gate.to(q.dtype)) * y_edge
        if y.dtype == torch.float16:
            y = y.float().clamp(-3e4, 3e4).to(x.dtype)
        x = x + self.drop1(self.out_proj(y.transpose(1, 2).reshape(B, S, D)))

        h2 = self.norm2(x)
        ff = self.linear2(self.drop_ff(F.gelu(self.linear1(h2))))
        if ff.dtype == torch.float16:
            ff = ff.float().clamp(-3e4, 3e4).to(h2.dtype)
        x = x + self.drop2(ff)
        return x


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
        q, k, v = self.qkv(h).view(B, S, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        scale = self.head_dim ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale + attn_bias.to(q.dtype)
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        if self.training and self.dropout_p > 0.0:
            probs = F.dropout(probs, p=self.dropout_p)
        y = torch.matmul(probs, v)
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
        self.encoder_arch = str(getattr(cfg, "encoder_arch", "pairwise_v1"))
        self.d_edge = int(getattr(cfg, "d_edge", 48))
        self.n_tri_peaks = int(getattr(cfg, "n_tri_peaks", 32))

        self.register_buffer("feat_median", torch.zeros(cfg.in_features, dtype=torch.float32))
        self.register_buffer("feat_scale", torch.ones(cfg.in_features, dtype=torch.float32))

        if self.encoder_arch == "gyro_cascade_v3":
            self.fourier_v3 = SplitMassDefectFourierV3(n_low=32, n_high=24, max_mz=cfg.max_mz)
            self.fourier_dim = self.fourier_v3.out_dim  # 152

            prec_in_dim = cfg.in_features + 6 + 8 + 2 * self.fourier_dim
            self.precursor_proj = nn.Sequential(
                nn.Linear(prec_in_dim, cfg.d_model * 2),
                nn.GELU(),
                nn.Linear(cfg.d_model * 2, cfg.d_model * self.n_prec_tokens),
                nn.LayerNorm(cfg.d_model * self.n_prec_tokens),
            )
            peak_in_dim = 3 * self.fourier_dim + 9
            self.peak_proj = nn.Sequential(
                nn.Linear(peak_in_dim, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model),
                nn.LayerNorm(cfg.d_model),
            )
            self.mz_rope = GyroContinuousMzRoPE(cfg.d_model // cfg.nhead, max_mz=cfg.max_mz)

            edge_log_wl = torch.exp(torch.linspace(math.log(500.0), math.log(0.5), 16))
            edge_chem_wl = torch.tensor(CHEM_WAVELENGTHS_V3_DA, dtype=torch.float32)
            edge_wl = torch.cat([edge_log_wl, edge_chem_wl], dim=0)  # 34 wavelengths
            self.register_buffer("edge_wavelengths", edge_wl)
            self.register_buffer("edge_inv_wavelengths", (2.0 * math.pi) / edge_wl)
            self.edge_in_dim = 2 * len(edge_wl) + 12  # 80
            self.edge_proj = nn.Sequential(
                nn.Linear(self.edge_in_dim, self.d_edge),
                nn.GELU(),
                nn.Linear(self.d_edge, self.d_edge),
                nn.LayerNorm(self.d_edge),
            )
            self.tri_updater = GyroThreeBodyCascadeUpdater(
                d_edge=self.d_edge,
                n_tri_peaks=self.n_tri_peaks,
                dropout=cfg.dropout,
            )
            self.encoder_layers = nn.ModuleList([
                GyroCascadeEncoderLayer(
                    d_model=cfg.d_model,
                    nhead=cfg.nhead,
                    dim_feedforward=cfg.dim_feedforward,
                    d_edge=self.d_edge,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.num_encoder_layers)
            ])
            self.encoder_norm = nn.LayerNorm(cfg.d_model)

            for mod in (self.precursor_proj, self.peak_proj, self.edge_proj, self.tri_updater, self.encoder_layers):
                for name, p in mod.named_parameters():
                    if name.endswith(("edge_val_gate", "edge_val_weight")):
                        continue
                    if p.dim() > 1:
                        if "out_proj.weight" in name or "linear2.weight" in name:
                            nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.num_encoder_layers))
                        elif "edge_attn_proj.2.weight" in name:
                            nn.init.normal_(p, std=0.01)
                        else:
                            nn.init.normal_(p, std=0.02)
                    elif "bias" in name:
                        nn.init.zeros_(p)
            nn.init.normal_(self.tri_updater.out_proj.weight, std=0.01)
            nn.init.constant_(self.tri_updater.out_gate.bias, -1.0)
        else:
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
        self._aux_decoder_list: List[SmilesDecoder] = []
        self.dual_policy_alpha: float = float(getattr(cfg, "dual_policy_alpha", 0.55))

        self.use_phys_obs_encoder = bool(getattr(cfg, "use_phys_obs_encoder", False))
        if self.use_phys_obs_encoder:
            self.phys_regime_proj = nn.Sequential(
                nn.Linear(14, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model * self.n_prec_tokens),
            )
            nn.init.normal_(self.phys_regime_proj[0].weight, std=0.02)
            nn.init.zeros_(self.phys_regime_proj[0].bias)
            if self.encoder_arch == "gyro_cascade_v3":
                nn.init.normal_(self.phys_regime_proj[2].weight, std=0.005)
            else:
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

        if self.encoder_arch == "gyro_cascade_v3":
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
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

                prec_fourier = torch.cat([self.fourier_v3(prec_mz), self.fourier_v3(neutral_mass)], dim=-1).squeeze(1)
                prec_in = torch.cat([features.float(), phys_extra, nm_md_harmonics, prec_fourier], dim=-1)

                mzs_f = mzs.float() * valid_peak
                loss_from_prec = torch.clamp(prec_mz - mzs_f, min=0.0, max=self.max_mz) * valid_peak
                loss_from_core = torch.clamp(core_ion_mz - mzs_f, min=0.0, max=self.max_mz) * valid_peak

                c_ints = torch.clamp(ints.float(), min=0.0) * valid_peak
                int_sum = c_ints.sum(dim=1, keepdim=True).clamp(min=1e-6)
                int_share_2d = c_ints / int_sum
                int_share = int_share_2d.unsqueeze(-1)
                c_ints_u = c_ints.unsqueeze(-1)

                phys_regime = None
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

                diff_kk = mzs_f.unsqueeze(2) - mzs_f.unsqueeze(1)
                valid_kk = valid_peak.unsqueeze(2) * valid_peak.unsqueeze(1)
                int_ratio_ji = (c_ints.unsqueeze(1) / (c_ints.unsqueeze(2) + 1e-4)).clamp(max=10.0)

                c13_match = torch.exp(-0.5 * ((diff_kk - 1.00335484) / 0.0045) ** 2) * valid_kk
                is_c13_peak = torch.tanh((c13_match * (c_ints.unsqueeze(1) > c_ints.unsqueeze(2)).float() * int_ratio_ji).sum(dim=2, keepdim=True))
                c13_daughter = torch.clamp((c13_match.transpose(1, 2) * int_ratio_ji).sum(dim=2, keepdim=True), min=0.0, max=1.5)

                m2_match = torch.exp(-0.5 * ((diff_kk - 1.99705) / 0.0065) ** 2) * valid_kk
                m2_daughter = torch.clamp((m2_match.transpose(1, 2) * int_ratio_ji).sum(dim=2, keepdim=True), min=0.0, max=2.0)

                in_5da = (torch.abs(diff_kk) <= 5.0) & (valid_kk > 0.5)
                neigh_ints = torch.where(in_5da, c_ints.unsqueeze(1).expand(B, K, K), torch.zeros_like(diff_kk))
                local_max_5da = neigh_ints.max(dim=2, keepdim=True).values
                local_dom_5da = (c_ints_u / (local_max_5da + 1e-4)).clamp(0.0, 1.0) * valid_peak.unsqueeze(-1)

                log_c_ints = torch.log(c_ints.clamp(min=1e-4)) * valid_peak
                n_val_pk = valid_peak.sum(dim=1, keepdim=True).clamp(min=1.0)
                mean_log_int = log_c_ints.sum(dim=1, keepdim=True) / n_val_pk
                rel_mean_log_i = (((log_c_ints - mean_log_int) / 4.0).clamp(-2.0, 2.0) * valid_peak).unsqueeze(-1)

                peak_int_feats = torch.cat([
                    torch.sqrt(c_ints_u),
                    torch.log1p(c_ints_u * 1000.0) / 7.0,
                    c_ints_u,
                    int_share,
                    0.5 * is_c13_peak,
                    0.5 * c13_daughter,
                    0.5 * m2_daughter,
                    local_dom_5da,
                    rel_mean_log_i,
                ], dim=-1)

                peak_in = torch.cat([
                    self.fourier_v3(mzs_f),
                    self.fourier_v3(loss_from_prec),
                    0.5 * self.fourier_v3(loss_from_core),
                    peak_int_feats,
                ], dim=-1) * valid_peak.unsqueeze(-1)

                S = self.n_prec_tokens + K
                prec_ref_mzs = torch.cat([prec_mz, core_ion_mz, neutral_mass, prec_mz], dim=1)[:, :self.n_prec_tokens]
                all_mzs = torch.cat([prec_ref_mzs, mzs_f], dim=1)
                cos_m, sin_m = self.mz_rope.get_cos_sin(all_mzs)

                dm_signed = all_mzs.unsqueeze(2) - all_mzs.unsqueeze(1)
                dm_abs = torch.abs(dm_signed)
                signed_phase = (
                    torch.remainder(dm_signed.unsqueeze(-1), self.edge_wavelengths.view(1, 1, 1, -1))
                    * self.edge_inv_wavelengths.view(1, 1, 1, -1)
                )
                dm_md = dm_abs - torch.round(dm_abs)
                dm_kch2 = dm_abs * (14.00000000 / 14.01565006)
                dm_kmd_ch2 = dm_kch2 - torch.round(dm_kch2)
                dm_ko = dm_abs * (16.00000000 / 15.99491462)
                dm_kmd_o = dm_ko - torch.round(dm_ko)

                all_log_int = torch.cat([
                    torch.zeros(B, self.n_prec_tokens, dtype=torch.float32, device=mzs.device),
                    torch.log(c_ints.clamp(min=1e-4)),
                ], dim=1)
                log_ratio_ij = ((all_log_int.unsqueeze(2) - all_log_int.unsqueeze(1)) / 6.0).clamp(-1.5, 1.5)
                all_sqrt_int = torch.cat([
                    torch.ones(B, self.n_prec_tokens, dtype=torch.float32, device=mzs.device),
                    torch.sqrt(c_ints),
                ], dim=1)
                prec_flag = torch.cat([
                    torch.ones(B, self.n_prec_tokens, dtype=torch.float32, device=mzs.device),
                    torch.zeros(B, K, dtype=torch.float32, device=mzs.device),
                ], dim=1)

                valid_tok = (~src_key_padding_mask).float()
                valid_ss = valid_tok.unsqueeze(2) * valid_tok.unsqueeze(1)

                edge_raw = torch.cat([
                    torch.sin(signed_phase),
                    torch.cos(signed_phase),
                    (dm_signed / self.max_mz).unsqueeze(-1),
                    (dm_abs / self.max_mz).unsqueeze(-1),
                    ((dm_signed > 1e-4).float() - (dm_signed < -1e-4).float()).unsqueeze(-1),
                    dm_md.unsqueeze(-1),
                    dm_kmd_ch2.unsqueeze(-1),
                    dm_kmd_o.unsqueeze(-1),
                    log_ratio_ij.unsqueeze(-1),
                    torch.tanh(log_ratio_ij * 2.0).unsqueeze(-1),
                    torch.abs(log_ratio_ij).unsqueeze(-1),
                    all_sqrt_int.unsqueeze(1).expand(B, S, S).unsqueeze(-1),
                    prec_flag.unsqueeze(2).expand(B, S, S).unsqueeze(-1),
                    prec_flag.unsqueeze(1).expand(B, S, S).unsqueeze(-1),
                ], dim=-1) * valid_ss.unsqueeze(-1)

                prec_prio = (100.0 - 0.1 * torch.arange(self.n_prec_tokens, device=mzs.device, dtype=torch.float32)).unsqueeze(0).expand(B, -1)
                peak_prio = torch.where(
                    peak_padding,
                    torch.full_like(c_ints, -1e9),
                    c_ints + 1e-5 * (mzs_f / self.max_mz),
                )
                prio = torch.cat([prec_prio, peak_prio], dim=1)
                pad_bias = torch.zeros(B, 1, 1, S, dtype=torch.float32, device=mzs.device).masked_fill(
                    src_key_padding_mask.view(B, 1, 1, S), -1e9
                )
                del signed_phase, dm_signed, dm_abs, dm_md, dm_kmd_ch2, dm_kmd_o, log_ratio_ij, diff_kk, c13_match, m2_match, neigh_ints

            p_dtype = self.precursor_proj[0].weight.dtype
            prec_tokens = self.precursor_proj(prec_in.to(p_dtype)).view(B, self.n_prec_tokens, self.d_model)
            if phys_regime is not None:
                prec_tokens = prec_tokens + self.phys_regime_proj(phys_regime.to(p_dtype)).view(B, self.n_prec_tokens, self.d_model)
            peak_tokens = (self.peak_proj(peak_in.to(p_dtype)) + prec_tokens[:, :1, :]) * valid_peak.unsqueeze(-1).to(prec_tokens.dtype)
            x = torch.cat([prec_tokens, peak_tokens], dim=1)
            del prec_in, peak_in

            E = self.edge_proj(edge_raw.to(p_dtype))
            del edge_raw
            E = E * valid_ss.unsqueeze(-1).to(E.dtype)
            E = self.tri_updater(E, prio, src_key_padding_mask)

            for layer in self.encoder_layers:
                x = layer(x, E, cos_m, sin_m, pad_bias)
            memory = self.encoder_norm(x)
            return memory, src_key_padding_mask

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

    @property
    def aux_decoder(self) -> Optional[SmilesDecoder]:
        return self._aux_decoder_list[0] if self._aux_decoder_list else None

    def set_aux_decoder(self, dec: Optional[SmilesDecoder]) -> None:
        self._aux_decoder_list = nn.ModuleList([dec] if dec is not None else [])

    def set_aux_decoders(self, dec_list: List[SmilesDecoder]) -> None:
        self._aux_decoder_list = nn.ModuleList([d for d in dec_list if d is not None])

    @property
    def active_decoder(self) -> SmilesDecoder:
        idx = int(getattr(self, "active_decoder_idx", 0))
        if idx > 0 and idx - 1 < len(self._aux_decoder_list):
            return self._aux_decoder_list[idx - 1]
        return self.smiles_decoder

    @torch.no_grad()
    def _decode_from_memory(
        self,
        decoder: SmilesDecoder,
        memory: torch.Tensor,
        src_key_padding_mask_base: torch.Tensor,
        num_samples: int,
        max_len: int,
        temperature: float,
        top_p: float,
        use_mt: bool,
        return_sampler_probs: bool = False,
        rl_stochastic_anchor: bool = False,
        rl_anchor_temp: float = 0.45,
    ):
        B = memory.shape[0]
        device = memory.device
        mem_kvs = decoder.precompute_mem_kv(memory, num_samples=num_samples)
        src_key_padding_mask = (
            src_key_padding_mask_base.repeat_interleave(num_samples, dim=0)
            if num_samples > 1
            else src_key_padding_mask_base
        )
        total_B = B * num_samples
        generated = torch.full((total_B, 1), self.bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(total_B, dtype=torch.bool, device=device)
        seq_logprob = torch.zeros(total_B, dtype=torch.float32, device=device)
        kv_caches = [[None, None] for _ in range(len(decoder.blocks))]
        step_probs_list: List[torch.Tensor] = []

        if use_mt and num_samples >= 4:
            t_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
            p_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
            n_low = max(1, int(round(0.35 * (num_samples - 1))))
            n_mid = max(1, int(round(0.35 * (num_samples - 1))))
            if rl_stochastic_anchor:
                t_per_s[0] = max(0.15, float(rl_anchor_temp))
                p_per_s[0] = 0.90
            else:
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
            next_logits = decoder.forward_step(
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
                if return_sampler_probs and bool(greedy_mask.any()):
                    one_hot_g = F.one_hot(argmax_tokens.squeeze(1), num_classes=probs.shape[-1]).to(probs.dtype)
                    probs = torch.where(greedy_mask.unsqueeze(1), one_hot_g, probs)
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
                if return_sampler_probs:
                    probs = F.one_hot(next_tokens.squeeze(1), num_classes=token_logprobs.shape[-1]).float()

            if return_sampler_probs:
                step_probs_list.append(probs.detach())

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
        if return_sampler_probs:
            if step_probs_list:
                sampler_probs = torch.stack(step_probs_list, dim=1)
                if num_samples > 1:
                    sampler_probs = sampler_probs.view(B, num_samples, -1, sampler_probs.shape[-1])
            else:
                v_dim = int(decoder.head.out_features)
                sampler_probs = (
                    torch.empty((B, num_samples, 0, v_dim), dtype=torch.float32, device=device)
                    if num_samples > 1
                    else torch.empty((total_B, 0, v_dim), dtype=torch.float32, device=device)
                )
            return generated, seq_logprob, sampler_probs
        return generated, seq_logprob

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
        return_sampler_probs: bool = False,
        rl_stochastic_anchor: bool = False,
        rl_anchor_temp: float = 0.45,
    ):
        self.eval()
        max_len = self.cfg.max_gen_len if max_len is None else max_len
        use_mt = bool(getattr(self.cfg, "use_multi_temp_schedule", False)) if multi_temp_schedule is None else bool(multi_temp_schedule)
        memory, src_key_padding_mask = self.encode(features, mzs, ints, lengths)

        if bool(getattr(self, "use_tri_policy_mode", False)) and not return_sampler_probs:
            generated, seq_logprob = self._decode_from_memory(
                self.active_decoder, memory, src_key_padding_mask, num_samples, max_len, temperature, top_p, use_mt
            )
            sampler_probs = None
        elif self.aux_decoder is not None and num_samples >= 8 and not return_sampler_probs:
            n1 = num_samples - (num_samples // 2)
            n2 = num_samples // 2
            gen1, lp1 = self._decode_from_memory(
                self.smiles_decoder, memory, src_key_padding_mask, n1, max_len, temperature, top_p, use_mt
            )
            gen2, lp2 = self._decode_from_memory(
                self.aux_decoder, memory, src_key_padding_mask, n2, max_len, temperature, top_p, use_mt
            )
            L1, L2 = gen1.shape[-1], gen2.shape[-1]
            if L1 < L2:
                gen1 = F.pad(gen1, (0, L2 - L1), value=self.pad_idx)
            elif L2 < L1:
                gen2 = F.pad(gen2, (0, L1 - L2), value=self.pad_idx)
            generated = torch.cat([gen1, gen2], dim=1)
            seq_logprob = torch.cat([lp1, lp2], dim=1)
            sampler_probs = None
        elif return_sampler_probs:
            generated, seq_logprob, sampler_probs = self._decode_from_memory(
                self.smiles_decoder,
                memory,
                src_key_padding_mask,
                num_samples,
                max_len,
                temperature,
                top_p,
                use_mt,
                return_sampler_probs=True,
                rl_stochastic_anchor=rl_stochastic_anchor,
                rl_anchor_temp=rl_anchor_temp,
            )
        else:
            generated, seq_logprob = self._decode_from_memory(
                self.smiles_decoder, memory, src_key_padding_mask, num_samples, max_len, temperature, top_p, use_mt
            )
            sampler_probs = None
        if return_sampler_probs:
            return (generated, seq_logprob, sampler_probs) if return_logprobs else (generated, sampler_probs)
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
        tri_mode = bool(getattr(self, "use_tri_policy_mode", False))
        prim_dec = self.active_decoder if tri_mode else self.smiles_decoder
        mem_kvs = prim_dec.precompute_mem_kv(memory, num_samples=num_samples)
        aux_dec = None if tri_mode else self.aux_decoder
        mem_kvs_aux = aux_dec.precompute_mem_kv(memory, num_samples=num_samples) if aux_dec is not None else None
        if num_samples > 1:
            src_key_padding_mask = src_key_padding_mask.repeat_interleave(num_samples, dim=0)

        total_B = total_spec * num_samples
        mol_B = B_mol * num_samples
        generated = torch.full((total_B, 1), self.bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(mol_B, dtype=torch.bool, device=device)
        seq_logprob = torch.zeros(mol_B, dtype=torch.float32, device=device)
        kv_caches = [[None, None] for _ in range(len(prim_dec.blocks))]
        kv_caches_aux = [[None, None] for _ in range(len(aux_dec.blocks))] if aux_dec is not None else None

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
        alpha_pol = float(getattr(self, "dual_policy_alpha", 0.55))
        log_a1 = math.log(max(alpha_pol, 1e-4))
        log_a2 = math.log(max(1.0 - alpha_pol, 1e-4))
        for step in range(max_len):
            next_logits = prim_dec.forward_step(
                generated[:, -1:], step, kv_caches, mem_pad=src_key_padding_mask, mem_kvs=mem_kvs
            )
            next_logits = torch.nan_to_num(next_logits.float(), nan=-1e4, posinf=1e4, neginf=-1e4)
            lp1 = torch.log_softmax(next_logits, dim=-1)
            if aux_dec is not None:
                next_logits_aux = aux_dec.forward_step(
                    generated[:, -1:], step, kv_caches_aux, mem_pad=src_key_padding_mask, mem_kvs=mem_kvs_aux
                )
                next_logits_aux = torch.nan_to_num(next_logits_aux.float(), nan=-1e4, posinf=1e4, neginf=-1e4)
                lp2 = torch.log_softmax(next_logits_aux, dim=-1)
                pol_moe = torch.logaddexp(lp1 + log_a1, lp2 + log_a2)
                pol_poe = alpha_pol * lp1 + (1.0 - alpha_pol) * lp2
                spec_lps = (0.50 * pol_moe + 0.50 * pol_poe).view(B_mol, M, num_samples, -1)
            else:
                spec_lps = lp1.view(B_mol, M, num_samples, -1)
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
        valid_mask = (tgt_rep != self.pad_idx).float()

        logits = self.smiles_decoder(dec_rep, mem=mem_rep, mem_pad=pad_rep)
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        tok_lp = log_probs.gather(-1, tgt_rep.unsqueeze(-1)).squeeze(-1)
        seq_lp1 = (tok_lp * valid_mask).sum(dim=-1).view(M, K)

        aux_dec = self.aux_decoder
        if aux_dec is not None:
            logits_aux = aux_dec(dec_rep, mem=mem_rep, mem_pad=pad_rep)
            log_probs_aux = torch.log_softmax(logits_aux.float(), dim=-1)
            tok_lp_aux = log_probs_aux.gather(-1, tgt_rep.unsqueeze(-1)).squeeze(-1)
            seq_lp2 = (tok_lp_aux * valid_mask).sum(dim=-1).view(M, K)
            alpha_pol = float(getattr(self, "dual_policy_alpha", 0.55))
            log_a1 = math.log(max(alpha_pol, 1e-4))
            log_a2 = math.log(max(1.0 - alpha_pol, 1e-4))
            lp_moe = torch.logaddexp(seq_lp1 + log_a1, seq_lp2 + log_a2)
            lp_poe = alpha_pol * seq_lp1 + (1.0 - alpha_pol) * seq_lp2
            return 0.50 * lp_moe + 0.50 * lp_poe
        return seq_lp1

    @torch.no_grad()
    def score_candidates_all_policies(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        dec_in_ids: torch.Tensor,
        target_ids: torch.Tensor,
        chunk_k: int = 32,
    ) -> List[torch.Tensor]:
        """Computes exact sequence log-probabilities [(M, K), ...] for primary + all auxiliary decoders sharing one encode()."""
        self.eval()
        M = features.shape[0]
        K, _ = dec_in_ids.shape
        memory, src_key_padding_mask = self.encode(features, mzs, ints, lengths)
        decoders = [self.smiles_decoder] + list(self._aux_decoder_list)
        out_lps: List[torch.Tensor] = [torch.empty((M, K), dtype=torch.float32, device=features.device) for _ in decoders]
        for k0 in range(0, K, chunk_k):
            k1 = min(K, k0 + chunk_k)
            kc = k1 - k0
            dec_sub = dec_in_ids[k0:k1]
            tgt_sub = target_ids[k0:k1]
            mem_rep = memory.repeat_interleave(kc, dim=0)
            pad_rep = src_key_padding_mask.repeat_interleave(kc, dim=0)
            dec_rep = dec_sub.repeat(M, 1)
            tgt_rep = tgt_sub.repeat(M, 1)
            valid_mask = (tgt_rep != self.pad_idx).float()
            for d_i, dec in enumerate(decoders):
                logits = dec(dec_rep, mem=mem_rep, mem_pad=pad_rep)
                log_probs = torch.log_softmax(logits.float(), dim=-1)
                tok_lp = log_probs.gather(-1, tgt_rep.unsqueeze(-1)).squeeze(-1)
                out_lps[d_i][:, k0:k1] = (tok_lp * valid_mask).sum(dim=-1).view(M, kc)
        return out_lps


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
_TAUTOMER_CANON.SetMaxTransforms(48)
_TAUTOMER_CANON.SetMaxTautomers(24)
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


# ==============================================================================
# Upgraded Numba 2-Bond Union-Find Cleavage Engine (exp12_numba_2bond_frag_physics)
# ==============================================================================
_FRAG_AMU = {
    "C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.9949146196,
    "P": 30.97376163, "S": 31.97207100, "F": 18.99840322, "Cl": 34.96885268,
    "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809, "K": 38.96370668,
    "Si": 27.9769265325, "B": 11.0093054, "Se": 79.9165213,
}
_FRAG_H = 1.00782503207
_FRAG_E = 0.00054857990
_FRAG_PROTON = _FRAG_H - _FRAG_E
_FRAG_NH4 = _FRAG_AMU["N"] + 4.0 * _FRAG_H
_FRAG_FORMATE = _FRAG_AMU["C"] + 2.0 * _FRAG_H + 2.0 * _FRAG_AMU["O"]
_FRAG_CARRIERS = {
    "[M+H]+": (_FRAG_PROTON,),
    "[M-H2O+H]+": (_FRAG_PROTON,),
    "[M-2H2O+H]+": (_FRAG_PROTON,),
    "[M+NH4]+": (_FRAG_PROTON, _FRAG_NH4 - _FRAG_E),
    "[M+Na]+": (_FRAG_PROTON, _FRAG_AMU["Na"] - _FRAG_E),
    "[M+K]+": (_FRAG_PROTON, _FRAG_AMU["K"] - _FRAG_E),
    "[M-H]-": (-_FRAG_PROTON,),
    "[M-H2O-H]-": (-_FRAG_PROTON,),
    "[M+CH2O2-H]-": (-_FRAG_PROTON, _FRAG_FORMATE - _FRAG_PROTON),
    "[M+FA-H]-": (-_FRAG_PROTON, _FRAG_FORMATE - _FRAG_PROTON),
    "[M+Cl]-": (-_FRAG_PROTON, _FRAG_AMU["Cl"] + _FRAG_E),
}
_FRAG_H_SHIFTS = (-2, -1, 0, 1, 2, 3)
_frag_v2_levels_cache: Dict[str, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]] = {}


@njit(cache=True, nogil=True)
def _uf_find(parent: np.ndarray, a: int) -> int:
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


@njit(cache=True, nogil=True)
def _uf_emit_components(
    n: int,
    w: np.ndarray,
    ea: np.ndarray,
    eb: np.ndarray,
    removed: np.ndarray,
    parent: np.ndarray,
    acc: np.ndarray,
    out_m: np.ndarray,
    out_k: np.ndarray,
    cnt: int,
    k: int,
) -> int:
    for a in range(n):
        parent[a] = a
        acc[a] = 0.0
    ncomp = n
    for e in range(ea.shape[0]):
        if removed[e]:
            continue
        ra = _uf_find(parent, ea[e])
        rb = _uf_find(parent, eb[e])
        if ra != rb:
            parent[ra] = rb
            ncomp -= 1
    if ncomp < 2:
        return cnt
    for a in range(n):
        r = _uf_find(parent, a)
        acc[r] += w[a]
    for a in range(n):
        if parent[a] == a:
            out_m[cnt] = acc[a]
            out_k[cnt] = k
            cnt += 1
    return cnt


@njit(cache=True, nogil=True)
def _uf_enumerate(
    n: int,
    w: np.ndarray,
    ea: np.ndarray,
    eb: np.ndarray,
    max_breaks: int,
    base_components: int,
) -> Tuple[np.ndarray, np.ndarray]:
    nb = ea.shape[0]
    n2 = nb * (nb - 1) // 2 if max_breaks >= 2 else 0
    cap = base_components + (base_components + 1) * nb + (base_components + 2) * n2
    out_m = np.empty(cap, np.float64)
    out_k = np.empty(cap, np.int8)
    parent = np.empty(n, np.int64)
    acc = np.empty(n, np.float64)
    removed = np.zeros(nb, np.bool_)
    cnt = 0
    for i in range(nb):
        removed[i] = True
        cnt = _uf_emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 1)
        if max_breaks >= 2:
            for j in range(i + 1, nb):
                removed[j] = True
                cnt = _uf_emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 2)
                removed[j] = False
        removed[i] = False
    return out_m[:cnt], out_k[:cnt]


def compute_fragment_levels_v2(smi: str, max_bonds_2: int = 100) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]:
    """Returns (k0_masses, k1_masses, k2_masses, mol_formula) using Numba 2-bond union-find cleavage."""
    if smi in _frag_v2_levels_cache:
        return _frag_v2_levels_cache[smi]
    res = None
    try:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
        if m is not None and m.GetNumAtoms() > 0:
            n_atoms = m.GetNumAtoms()
            w = np.empty(n_atoms, np.float64)
            for a in m.GetAtoms():
                s = a.GetSymbol()
                am = _FRAG_AMU.get(s)
                if am is None:
                    am = _PT.GetMostCommonIsotopeMass(s)
                w[a.GetIdx()] = am + a.GetTotalNumHs() * _FRAG_H
            ea = np.array([b.GetBeginAtomIdx() for b in m.GetBonds()], np.int64)
            eb = np.array([b.GetEndAtomIdx() for b in m.GetBonds()], np.int64)
            frags = Chem.GetMolFrags(m)
            npieces = len(frags)
            nb = len(ea)
            mb = 2 if nb <= max_bonds_2 else 1
            if npieces > 1:
                k0_arr = np.unique(np.concatenate([[w.sum()], [w[list(ix)].sum() for ix in frags]]))
            else:
                k0_arr = np.array([w.sum()], dtype=np.float64)
            form_s = rdMolDescriptors.CalcMolFormula(m)
            if nb == 0:
                empty = np.zeros(0, dtype=np.float64)
                res = (k0_arr, empty, empty, form_s)
            else:
                fm, fk = _uf_enumerate(n_atoms, w, ea, eb, mb, npieces)
                fm = np.concatenate([k0_arr, fm])
                fk = np.concatenate([np.zeros(len(k0_arr), np.int8), fk])
                key = np.round(fm, 5)
                order = np.lexsort((fk, key))
                key, fm, fk = key[order], fm[order], fk[order]
                first = np.ones(len(key), dtype=bool)
                first[1:] = key[1:] != key[:-1]
                fm, fk = fm[first], fk[first]
                res = (
                    np.sort(fm[fk == 0]),
                    np.sort(fm[fk == 1]),
                    np.sort(fm[fk == 2]),
                    form_s,
                )
    except Exception:
        res = None
    if len(_frag_v2_levels_cache) > 100_000:
        _frag_v2_levels_cache.clear()
    _frag_v2_levels_cache[smi] = res
    return res


def _get_adduct_carriers(adduct_s: str, ion_mode: float) -> Tuple[float, ...]:
    c = _FRAG_CARRIERS.get(adduct_s)
    if c is not None:
        return c
    if isinstance(adduct_s, str):
        if "NH4" in adduct_s:
            return (_FRAG_PROTON, _FRAG_NH4 - _FRAG_E)
        if "Na" in adduct_s:
            return (_FRAG_PROTON, _FRAG_AMU["Na"] - _FRAG_E)
        if "K" in adduct_s:
            return (_FRAG_PROTON, _FRAG_AMU["K"] - _FRAG_E)
        if "CH2O2" in adduct_s or "FA" in adduct_s:
            return (-_FRAG_PROTON, _FRAG_FORMATE - _FRAG_PROTON)
        if "Cl" in adduct_s and adduct_s.endswith("-"):
            return (-_FRAG_PROTON, _FRAG_AMU["Cl"] + _FRAG_E)
        if adduct_s.endswith("-"):
            return (-_FRAG_PROTON,)
        if adduct_s.endswith("+"):
            return (_FRAG_PROTON,)
    return (_FRAG_PROTON,) if ion_mode > 0.0 else (-_FRAG_PROTON,)


def apply_pool_frag_mode(pools: Dict[Any, Dict[str, dict]], frag_mode: str = "v1") -> None:
    """Selects which precomputed fragment score view is mapped into e['frag_score'] for rank_pool_entries."""
    for _, pool in pools.items():
        for _, e in pool.items():
            if frag_mode == "v1":
                e["frag_score"] = float(e.get("frag_score_v1", 0.0))
            elif frag_mode == "v2_all":
                e["frag_score"] = float(e.get("frag_v2_all", 0.0))
            elif frag_mode == "v2_sub":
                e["frag_score"] = float(e.get("frag_v2_sub", 0.0))
            elif frag_mode == "v2_iso_gap":
                e["frag_score"] = float(e.get("frag_v2_iso_gap", 0.0))
            elif frag_mode == "v2_sub_gap":
                e["frag_score"] = float(e.get("frag_v2_sub_gap", 0.0))
            elif frag_mode == "v2_iso_z":
                e["frag_score"] = float(e.get("frag_v2_iso_z", 0.0))
            elif frag_mode == "v2_hybrid":
                e["frag_score"] = float(e.get("frag_v2_hybrid", 0.0))
            elif frag_mode == "v1_v2_hybrid":
                e["frag_score"] = float(e.get("frag_v1_v2_hybrid", 0.0))
            elif frag_mode == "v2_unc_gated":
                ug = float(e.get("unc_gate", 1.0))
                e["frag_score"] = (
                    0.22 * float(e.get("frag_score_v1", 0.0))
                    + ug * (0.28 * float(e.get("frag_v2_sub_gap", 0.0)) + 0.28 * float(e.get("frag_v2_iso_z", 0.0)))
                )
            else:
                e["frag_score"] = float(e.get("frag_score_v1", 0.0))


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
    """Computes physical in-silico bond-cleavage MS2 peak explanation scores (v1 and Numba 2-bond v2 + formula-group norms)."""
    # Warmup Numba kernel once
    compute_fragment_levels_v2("CCOC(=O)c1ccccc1O")

    tol_v1 = float(getattr(cfg, "frag_mz_tol_da", 0.012))
    inv_2sig2_v1 = 1.0 / max(2.0 * ((0.55 * tol_v1) ** 2), 1e-8)
    tol_v2 = float(getattr(cfg, "frag_v2_tol_da", 0.005))
    w1_v2 = float(getattr(cfg, "frag_v2_w1", 1.0))
    w2_v2 = float(getattr(cfg, "frag_v2_w2", 0.6))
    frag_mode = str(getattr(cfg, "frag_mode", "v1"))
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
        obs_spectra_v1 = []
        obs_spectra_v2_all = []
        obs_spectra_v2_sub = []

        for r in m_rows:
            a = int(offsets[r])
            b = a + int(lengths[r])
            if b <= a:
                continue
            prec = float(features_mmap[r, 1])
            ion_mode = float(features_mmap[r, 0])
            adduct_s = str(adduct_arr[r]) if adduct_arr is not None else "[M+H]+"

            # v1 spectrum prep (max 80 peaks, sqrt intensity, sub-precursor)
            qm, qp = clean_peaks(mzs_flat[a:b], ints_flat[a:b], max_peaks=80, rel_floor=0.005)
            frag_mask = (qm >= 30.0) & (qm < prec - 12.0)
            if int(frag_mask.sum()) >= 2:
                fq_m = qm[frag_mask]
                fq_w = np.sqrt(qp[frag_mask])
                fq_w = fq_w / max(float(fq_w.sum()), 1e-8)
                obs_spectra_v1.append((fq_m, fq_w, ion_mode, adduct_s, max(prec, 100.0)))

            # v2 spectrum prep (linear intensity, adduct-specific dual carriers, h_shifts -2..+3)
            raw_mz = np.asarray(mzs_flat[a:b], dtype=np.float64).ravel()
            raw_it = np.asarray(ints_flat[a:b], dtype=np.float64).ravel()
            ok = np.isfinite(raw_mz) & np.isfinite(raw_it) & (raw_it > 0.0)
            mz_v2, it_v2 = raw_mz[ok], raw_it[ok]
            if len(mz_v2) > 0:
                carriers = _get_adduct_carriers(adduct_s, ion_mode)
                shifts_v2 = np.array([car + dh * _FRAG_H for car in carriers for dh in _FRAG_H_SHIFTS], dtype=np.float64)
                ns = len(shifts_v2)
                tot_all = float(it_v2.sum())
                if tot_all > 0.0:
                    iw_all = it_v2 / tot_all
                    q_all = (mz_v2[None, :] - shifts_v2[:, None]).ravel()
                    obs_spectra_v2_all.append((iw_all, q_all, ns, len(mz_v2)))
                sub_mask = (mz_v2 >= 25.0) & (mz_v2 < prec - 3.5)
                if int(sub_mask.sum()) >= 1:
                    mz_sub = mz_v2[sub_mask]
                    it_sub = it_v2[sub_mask]
                    tot_sub = float(it_sub.sum())
                    if tot_sub > 0.0:
                        iw_sub = it_sub / tot_sub
                        q_sub = (mz_sub[None, :] - shifts_v2[:, None]).ravel()
                        obs_spectra_v2_sub.append((iw_sub, q_sub, ns, len(mz_sub)))

        if not obs_spectra_v1 and not obs_spectra_v2_all:
            continue

        # Score each candidate in the molecule's pool
        form_groups: Dict[str, List[dict]] = {}
        for ik, e in pool.items():
            if nm > 0 and abs(e["mass"] - nm) > cfg.mass_tol_da:
                e["frag_score_v1"] = 0.0
                e["frag_v2_all"] = 0.0
                e["frag_v2_sub"] = 0.0
                e["frag_v2_iso_gap"] = 0.0
                e["frag_v2_sub_gap"] = 0.0
                e["frag_v2_iso_z"] = 0.0
                e["frag_v2_hybrid"] = 0.0
                e["frag_v1_v2_hybrid"] = 0.0
                e["frag_score"] = 0.0
                continue

            # 1. Compute v1 score
            s_v1 = 0.0
            sub_m = compute_neutral_subfragment_masses(e["smiles"])
            if len(sub_m) > 0 and obs_spectra_v1:
                spec_scores = []
                cand_m = float(e["mass"])
                losses = cand_m - sub_m
                losses = losses[(losses >= 14.0) & (losses <= 0.65 * cand_m)]
                for fq_m, fq_w, ion_mode, adduct_s, prec_mz in obs_spectra_v1:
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
                    hit = np.where(dm <= tol_v1, np.exp(-dm * dm * inv_2sig2_v1), 0.0)
                    explained = float(np.sum(fq_w * hit))
                    expected_bg = min(0.30, len(theo) * (1.2 * tol_v1) / max(prec_mz, 150.0))
                    spec_scores.append(explained - expected_bg)
                if spec_scores:
                    s_v1 = float(np.mean(spec_scores))
            e["frag_score_v1"] = s_v1

            # 2. Compute v2 Numba 2-bond union-find cleavage scores (all peaks & sub-precursor peaks)
            s_v2_all = 0.0
            s_v2_sub = 0.0
            lv_info = compute_fragment_levels_v2(e["smiles"])
            if lv_info is not None:
                k0_arr, k1_arr, k2_arr, form_s = lv_info
                e["mol_formula"] = form_s
                form_groups.setdefault(form_s, []).append(e)
                if obs_spectra_v2_all:
                    levels_all = (k0_arr, k1_arr, k2_arr)
                    weights_all = (1.0, w1_v2, w2_v2)
                    sc_all = []
                    for iw, q, ns, npk in obs_spectra_v2_all:
                        best = np.zeros(npk, dtype=np.float64)
                        for arr, wt in zip(levels_all, weights_all):
                            if len(arr) == 0 or wt <= 0.0:
                                continue
                            a_idx = np.searchsorted(arr, q - tol_v2, "left")
                            b_idx = np.searchsorted(arr, q + tol_v2, "right")
                            hit = (b_idx > a_idx).reshape(ns, npk).any(axis=0)
                            best = np.where(hit & (wt > best), wt, best)
                        sc_all.append(float(iw @ best))
                    s_v2_all = float(np.mean(sc_all))
                if obs_spectra_v2_sub:
                    levels_sub = (k1_arr, k2_arr)
                    weights_sub = (w1_v2, w2_v2)
                    sc_sub = []
                    for iw, q, ns, npk in obs_spectra_v2_sub:
                        best = np.zeros(npk, dtype=np.float64)
                        for arr, wt in zip(levels_sub, weights_sub):
                            if len(arr) == 0 or wt <= 0.0:
                                continue
                            a_idx = np.searchsorted(arr, q - tol_v2, "left")
                            b_idx = np.searchsorted(arr, q + tol_v2, "right")
                            hit = (b_idx > a_idx).reshape(ns, npk).any(axis=0)
                            best = np.where(hit & (wt > best), wt, best)
                        sc_sub.append(float(iw @ best))
                    s_v2_sub = float(np.mean(sc_sub))
            else:
                form_s = f"m_{round(float(e['mass']), 3)}"
                e["mol_formula"] = form_s
                form_groups.setdefault(form_s, []).append(e)

            e["frag_v2_all"] = s_v2_all
            e["frag_v2_sub"] = s_v2_sub
            n_scored += 1

        # 3. Same-formula isomer group normalization (cov_vs_lead & iso_z within each formula group)
        for form_s, grp in form_groups.items():
            vals_all = np.array([float(x["frag_v2_all"]) for x in grp], dtype=np.float64)
            vals_sub = np.array([float(x["frag_v2_sub"]) for x in grp], dtype=np.float64)
            max_all = float(vals_all.max()) if len(vals_all) > 0 else 0.0
            max_sub = float(vals_sub.max()) if len(vals_sub) > 0 else 0.0
            if len(grp) >= 2:
                mean_all = float(vals_all.mean())
                std_all = max(float(vals_all.std()), 0.03)
                z_all = np.clip((vals_all - mean_all) / std_all, -2.5, 2.5)
            else:
                z_all = np.zeros(len(grp), dtype=np.float64)
            for idx_g, x in enumerate(grp):
                gap_all = float(vals_all[idx_g] - max_all)  # <= 0, 0 for lead isomer in formula
                gap_sub = float(vals_sub[idx_g] - max_sub)
                iso_z = float(z_all[idx_g])
                x["frag_v2_iso_gap"] = gap_all
                x["frag_v2_sub_gap"] = gap_sub
                x["frag_v2_iso_z"] = iso_z
                x["frag_v2_hybrid"] = 0.55 * float(vals_all[idx_g]) + 0.45 * gap_all + 0.10 * iso_z
                x["frag_v1_v2_hybrid"] = (
                    0.45 * float(x.get("frag_score_v1", 0.0))
                    + 0.55 * float(vals_all[idx_g])
                    + 0.35 * gap_all
                    + 0.08 * iso_z
                )

    apply_pool_frag_mode(pools, frag_mode)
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
    policy_idx: int = 0,
    num_samples_override: Optional[int] = None,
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
    num_s = int(num_samples_override) if num_samples_override is not None else int(getattr(cfg, "num_consensus_samples", 16))
    if num_s <= 0:
        return 0, 0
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
                                "pol_votes": {policy_idx: float(vote_w)},
                                "pol_lp_sum": {policy_idx: lp_val * float(vote_w)},
                                "pol_best_lp": {policy_idx: lp_val},
                                "pol_lps": {policy_idx: [lp_val]},
                            }
                        else:
                            ent["votes"] += vote_w
                            ent["lp"] += lp_val * vote_w
                            ent["lps"].append(lp_val)
                            ent["cons_lp"] = max(float(ent.get("cons_lp", -1e9)), lp_val)
                            if lp_val > ent["best_lp"]:
                                ent["best_lp"] = lp_val
                                ent["smiles"] = smi
                            pv = ent.setdefault("pol_votes", {})
                            pv[policy_idx] = pv.get(policy_idx, 0.0) + float(vote_w)
                            plp = ent.setdefault("pol_lp_sum", {})
                            plp[policy_idx] = plp.get(policy_idx, 0.0) + lp_val * float(vote_w)
                            pbl = ent.setdefault("pol_best_lp", {})
                            if lp_val > pbl.get(policy_idx, -1e9):
                                pbl[policy_idx] = lp_val
                            ent.setdefault("pol_lps", {}).setdefault(policy_idx, []).append(lp_val)
    return n_cons_sampled, n_cons_new


def build_mol_merged_spec_items_from_ds(
    eval_ds: MassSpecDataset,
    ds_indices: List[int],
) -> List[Dict[str, Any]]:
    """Builds same-adduct multi-energy merged spectrum items (base-peak normalized) for a molecule."""
    if len(ds_indices) < 2:
        return []
    by_prec_grp: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for idx in ds_indices:
        actual_idx = int(eval_ds.indices[idx]) if eval_ds.indices is not None else idx
        raw_f = np.nan_to_num(np.asarray(eval_ds.features[actual_idx], dtype=np.float32).copy(), nan=0.0, posinf=0.0, neginf=0.0)
        if eval_ds.ce_override is not None:
            ce_v = float(eval_ds.ce_override[actual_idx])
            if math.isfinite(ce_v) and ce_v > 0.0:
                raw_f[2] = ce_v
        if not math.isfinite(float(raw_f[2])) or float(raw_f[2]) <= 0.0:
            raw_f[2] = 35.0
        start = int(eval_ds.offsets[actual_idx])
        k = int(eval_ds.lengths[actual_idx])
        if k <= 0:
            continue
        mz_sl = eval_ds.mzs[start:start + k]
        int_sl = eval_ds.ints[start:start + k]
        pkey = (int(round(float(raw_f[0]))), int(round(float(raw_f[1]) * 5.0)))
        by_prec_grp.setdefault(pkey, []).append((raw_f, mz_sl, int_sl))

    out_items: List[Dict[str, Any]] = []
    for _, grp in by_prec_grp.items():
        if len(grp) < 2:
            continue
        m_mer, i_mer = merge_molecule_peaks(
            [g[1] for g in grp],
            [g[2] for g in grp],
            merge_tol_da=0.005,
            max_peaks=eval_ds.max_peaks or 128,
            min_rel_int=eval_ds.min_peak_rel_int,
        )
        if len(m_mer) >= 4:
            mean_rf = np.mean(np.stack([g[0] for g in grp], axis=0), axis=0)
            feat = mean_rf[eval_ds.feature_idx]
            if eval_ds.scaler is not None:
                feat = eval_ds.scaler.transform(feat)
            out_items.append({
                "features": torch.from_numpy(feat),
                "mzs": torch.from_numpy(m_mer),
                "intensities": torch.from_numpy(i_mer),
                "length": len(m_mer),
            })
    return out_items


def augment_pools_with_merged_spectrum(
    gen_model: SpectralSmilesTransformer,
    eval_ds: MassSpecDataset,
    row_mol_ids: np.ndarray,
    pools: Dict[Any, Dict[str, dict]],
    smiles_tokenizer: SmilesTokenizer,
    cfg: S2SConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
    policy_idx: int = 0,
    num_samples_override: Optional[int] = None,
) -> Tuple[int, int]:
    """Samples candidates directly from the molecule's multi-energy merged spectrum across PairwiseEncoder."""
    gen_model.eval()
    mol_to_ds_idx: Dict[Any, List[int]] = {}
    for ds_i, m in enumerate(row_mol_ids):
        mol_to_ds_idx.setdefault(m, []).append(ds_i)

    num_s = int(num_samples_override) if num_samples_override is not None else int(getattr(cfg, "merged_spec_samples_eval", 16))
    if num_s <= 0:
        return 0, 0

    merged_mol_items: List[Tuple[Any, Dict[str, Any]]] = []
    for m, ds_indices in mol_to_ds_idx.items():
        if len(ds_indices) >= 2:
            for m_item in build_mol_merged_spec_items_from_ds(eval_ds, ds_indices):
                merged_mol_items.append((m, m_item))

    if not merged_mol_items:
        return 0, 0

    n_mer_sampled = 0
    n_mer_new = 0
    bs = max(1, int(getattr(cfg, "gen_batch_size", 16)))
    with torch.no_grad():
        for start_i in range(0, len(merged_mol_items), bs):
            chunk = merged_mol_items[start_i : start_i + bs]
            b = collate_spectral_batch([x[1] for x in chunk], pad_idx=smiles_tokenizer.pad_idx)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                toks, lps = gen_model.generate(
                    b["features"].to(device),
                    b["mzs"].to(device),
                    b["intensities"].to(device),
                    b["lengths"].to(device),
                    max_len=cfg.max_gen_len,
                    num_samples=num_s,
                    temperature=cfg.sample_temperature,
                    top_p=cfg.sample_top_p,
                    return_logprobs=True,
                )
            toks_list = toks.cpu().tolist()
            lps_arr = lps.float().cpu().numpy()
            for b_i, (m, _) in enumerate(chunk):
                pool = pools.setdefault(m, {})
                for s_i in range(num_s):
                    n_mer_sampled += 1
                    info = parse_candidate(smiles_tokenizer.decode(toks_list[b_i][s_i]))
                    if info is None:
                        continue
                    smi, mk, mass = info
                    lp_val = float(lps_arr[b_i, s_i])
                    ent = pool.get(mk)
                    vote_w = float(getattr(cfg, "merged_spec_vote_weight", 0.25))
                    if ent is None:
                        n_mer_new += 1
                        pool[mk] = {
                            "smiles": smi,
                            "mass": mass,
                            "votes": vote_w,
                            "lp": lp_val * vote_w,
                            "best_lp": lp_val,
                            "lps": [lp_val],
                            "from_merged_spec": True,
                            "pol_votes": {policy_idx: float(vote_w)},
                            "pol_lp_sum": {policy_idx: lp_val * float(vote_w)},
                            "pol_best_lp": {policy_idx: lp_val},
                            "pol_lps": {policy_idx: [lp_val]},
                            "mer_pol_votes": {policy_idx: 1.0},
                            "mer_pol_lp_sum": {policy_idx: lp_val},
                        }
                    else:
                        ent["votes"] += vote_w
                        ent["lp"] += lp_val * vote_w
                        ent["lps"].append(lp_val)
                        if lp_val > ent["best_lp"]:
                            ent["best_lp"] = lp_val
                            ent["smiles"] = smi
                        pv = ent.setdefault("pol_votes", {})
                        pv[policy_idx] = pv.get(policy_idx, 0.0) + float(vote_w)
                        plp = ent.setdefault("pol_lp_sum", {})
                        plp[policy_idx] = plp.get(policy_idx, 0.0) + lp_val * float(vote_w)
                        pbl = ent.setdefault("pol_best_lp", {})
                        if lp_val > pbl.get(policy_idx, -1e9):
                            pbl[policy_idx] = lp_val
                        ent.setdefault("pol_lps", {}).setdefault(policy_idx, []).append(lp_val)
                        mpv = ent.setdefault("mer_pol_votes", {})
                        mpv[policy_idx] = mpv.get(policy_idx, 0.0) + 1.0
                        mplp = ent.setdefault("mer_pol_lp_sum", {})
                        mplp[policy_idx] = mplp.get(policy_idx, 0.0) + lp_val
    return n_mer_sampled, n_mer_new


def apply_tri_policy_blend(
    pools: Dict[Any, Dict[str, dict]],
    pol_weights: Tuple[float, ...],
    pol_agree_bonus: float = 0.08,
    pol_norms: Optional[Tuple[float, ...]] = None,
    tf_pol_weights: Optional[Tuple[float, ...]] = None,
) -> None:
    """Updates candidate votes, lps, cross-policy agreement bonus, and teacher-forced scores given policy mixture weights."""
    P = len(pol_weights)
    tw = tf_pol_weights if tf_pol_weights is not None else pol_weights
    for _, pool in pools.items():
        for _, e in pool.items():
            pv = e.get("pol_votes")
            if not pv:
                continue
            plp = e.get("pol_lp_sum", {})
            pbl = e.get("pol_best_lp", {})
            plps = e.get("pol_lps", {})
            v_tot = 0.0
            lp_tot = 0.0
            n_pol_hit = 0
            combined_lps: List[float] = []
            best_gen_lp = -1e9
            for p in range(P):
                wp = float(pol_weights[p])
                if wp <= 0.0:
                    continue
                norm_p = float(pol_norms[p]) if pol_norms is not None and p < len(pol_norms) else 1.0
                vp = float(pv.get(p, 0.0))
                if vp > 0.0:
                    n_pol_hit += 1
                    v_tot += wp * norm_p * vp
                    lp_tot += wp * norm_p * float(plp.get(p, 0.0))
                    if float(pbl.get(p, -1e9)) > best_gen_lp:
                        best_gen_lp = float(pbl[p])
                    combined_lps.extend(plps.get(p, []))
            e["votes"] = v_tot
            e["lp"] = lp_tot
            e["lps"] = combined_lps if combined_lps else [-20.0]
            e["pol_agree_score"] = float(pol_agree_bonus) * float(max(0, n_pol_hit - 1))

            ptf = e.get("pol_tf_prob")
            if ptf and v_tot > 0.0:
                ptf_mlp = e.get("pol_tf_mean_lp", {})
                ptf_xlp = e.get("pol_tf_max_lp", {})
                tw_sum = sum(float(tw[p]) for p in range(len(tw)) if float(tw[p]) > 0.0 and p in ptf)
                if tw_sum > 0.0:
                    tf_p = sum(float(tw[p]) * ptf[p] for p in range(len(tw)) if float(tw[p]) > 0.0 and p in ptf) / tw_sum
                    tf_mlp = sum(float(tw[p]) * ptf_mlp[p] for p in range(len(tw)) if float(tw[p]) > 0.0 and p in ptf_mlp) / tw_sum
                    tf_xlp = sum(float(tw[p]) * ptf_xlp[p] for p in range(len(tw)) if float(tw[p]) > 0.0 and p in ptf_xlp) / tw_sum
                    tf_geom = math.exp(max(min(tf_mlp, 0.0), -30.0))
                    e["tf_prob_mean"] = float(tf_p)
                    e["tf_geom_prob"] = float(tf_geom)
                    e["tf_mean_lp"] = float(tf_mlp)
                    e["tf_max_lp"] = float(tf_xlp)
                    e["best_lp"] = max(best_gen_lp, float(tf_xlp))
                else:
                    e.pop("tf_prob_mean", None)
                    e["best_lp"] = best_gen_lp
            else:
                e.pop("tf_prob_mean", None)
                e["best_lp"] = best_gen_lp if v_tot > 0.0 else -25.0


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
    include_merged: bool = False,
) -> int:
    """Evaluates exact teacher-forced log-likelihood of top-K candidates across all M spectra of each molecule."""
    gen_model.eval()
    mol_to_ds_idx: Dict[Any, List[int]] = {}
    for ds_i, m in enumerate(row_mol_ids):
        mol_to_ds_idx.setdefault(m, []).append(ds_i)

    top_k = int(getattr(cfg, "tf_rescore_top_k", 48))
    tri_mode = bool(getattr(gen_model, "use_tri_policy_mode", False)) and len(gen_model._aux_decoder_list) > 0
    n_rescored = 0
    with torch.no_grad():
        for m, pool in pools.items():
            if not pool:
                continue
            ds_indices = mol_to_ds_idx.get(m, [])
            if not ds_indices:
                continue
            nm = neutral_by_mol.get(m, 0.0)
            if tri_mode:
                # Guarantee 100% of top-K candidates from every policy (0, 1, 2) are rescored
                cand_map = {}
                for p_i in range(1 + len(gen_model._aux_decoder_list)):
                    cands_pi = sorted(
                        [(ik, e) for ik, e in pool.items() if e.get("pol_votes", {}).get(p_i, 0.0) > 0.0],
                        key=lambda kv, p=p_i: (
                            0 if (nm > 0 and abs(kv[1]["mass"] - nm) <= cfg.mass_tol_da) else 1,
                            -kv[1].get("pol_votes", {}).get(p, 0.0),
                            -kv[1].get("pol_best_lp", {}).get(p, -1e9),
                        ),
                    )[:top_k]
                    for ik, e in cands_pi:
                        if ik not in cand_map:
                            cand_map[ik] = e
                cands = list(cand_map.items())
            else:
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
            n_sin = len(batch_items)
            merged_items = build_mol_merged_spec_items_from_ds(eval_ds, ds_indices) if include_merged else []
            if merged_items:
                batch_items = batch_items + merged_items
                w_mer = float(getattr(cfg, "merged_spec_tf_weight", 0.25))
                sp_w = np.array([1.0] * n_sin + [w_mer * n_sin / len(merged_items)] * len(merged_items), dtype=np.float64)
                sp_w = (sp_w / sp_w.sum())[:, None]
            else:
                sp_w = np.full((n_sin, 1), 1.0 / max(n_sin, 1), dtype=np.float64)
            b = collate_spectral_batch(batch_items, pad_idx=smiles_tokenizer.pad_idx)
            if tri_mode:
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    all_seq_lps = gen_model.score_candidates_all_policies(
                        b["features"].to(device),
                        b["mzs"].to(device),
                        b["intensities"].to(device),
                        b["lengths"].to(device),
                        dec_tensor,
                        tgt_tensor,
                    )
                for p_i, seq_lp_p in enumerate(all_seq_lps):
                    seq_lp_np = seq_lp_p.float().cpu().numpy()
                    probs_np = np.exp(np.clip(seq_lp_np, -30.0, 0.0))
                    mean_probs = (probs_np * sp_w).sum(axis=0)
                    lme_lps = np.log(np.clip(mean_probs, 1e-13, 1.0))
                    mean_lps = 0.70 * lme_lps + 0.30 * (np.clip(seq_lp_np, -18.0, 0.0) * sp_w).sum(axis=0)
                    max_lps = seq_lp_np.max(axis=0)
                    geom_probs = np.exp(np.clip(mean_lps, -30.0, 0.0))
                    for k_i, (ik, e) in enumerate(valid_cands):
                        e.setdefault("pol_tf_prob", {})[p_i] = float(mean_probs[k_i])
                        e.setdefault("pol_tf_geom", {})[p_i] = float(geom_probs[k_i])
                        e.setdefault("pol_tf_mean_lp", {})[p_i] = float(mean_lps[k_i])
                        e.setdefault("pol_tf_max_lp", {})[p_i] = float(max_lps[k_i])
                n_rescored += K
            else:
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
                mean_probs = (probs_np * sp_w).sum(axis=0)
                lme_lps = np.log(np.clip(mean_probs, 1e-13, 1.0))
                mean_lps = 0.70 * lme_lps + 0.30 * (np.clip(seq_lp_np, -18.0, 0.0) * sp_w).sum(axis=0)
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
    if tri_mode:
        apply_tri_policy_blend(pools, cfg.tri_policy_weights, cfg.pol_agree_bonus)
    return n_rescored


_fp_scaf_cache: Dict[str, Tuple[Any, str]] = {}
_lm_score_cache: Dict[str, Tuple[float, float]] = {}


def _get_fp_and_scaf(smi: str) -> Tuple[Any, str]:
    if smi not in _fp_scaf_cache:
        fp = None
        scaf = ""
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                core = MurckoScaffold.GetScaffoldForMol(mol)
                scaf = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core), canonical=True) if core.GetNumAtoms() > 0 else ""
        except Exception:
            pass
        if len(_fp_scaf_cache) > 100_000:
            _fp_scaf_cache.clear()
        _fp_scaf_cache[smi] = (fp, scaf)
    return _fp_scaf_cache[smi]


def score_pools_mbr_and_lm(
    pools: Dict[Any, Dict[str, dict]],
    neutral_by_mol: Dict[Any, float],
    smiles_tokenizer: SmilesTokenizer,
    cfg: S2SConfig,
    device: torch.device,
    lm_prior_model: Optional[SmilesDecoder] = None,
    fallback_decoder: Optional[SmilesDecoder] = None,
) -> int:
    """Scores candidate pools with Pretrained Chemical LM Prior P_LM(Y) and Minimum Bayes Risk (MBR) Tanimoto & Scaffold consensus."""
    dec_model = lm_prior_model if lm_prior_model is not None else fallback_decoder
    all_smiles = set()
    for pool in pools.values():
        for e in pool.values():
            if e["smiles"] not in _lm_score_cache:
                all_smiles.add(e["smiles"])
    smiles_list = sorted(all_smiles)

    if dec_model is not None and smiles_list:
        dec_model.eval()
        bs = 256
        with torch.no_grad():
            for i in range(0, len(smiles_list), bs):
                batch_smi = smiles_list[i : i + bs]
                dec_rows, tgt_rows, lens = [], [], []
                for s in batch_smi:
                    toks = smiles_tokenizer.tokenize(s)[: cfg.max_smiles_len - 1]
                    tids = [smiles_tokenizer.token_to_id.get(t, smiles_tokenizer.unk_idx) for t in toks]
                    dec_rows.append([smiles_tokenizer.bos_idx] + tids)
                    tgt_rows.append(tids + [smiles_tokenizer.eos_idx])
                    lens.append(len(tids) + 1)
                max_L = max(lens) if lens else 1
                dec_t = torch.full((len(batch_smi), max_L), smiles_tokenizer.pad_idx, dtype=torch.long, device=device)
                tgt_t = torch.full((len(batch_smi), max_L), smiles_tokenizer.pad_idx, dtype=torch.long, device=device)
                for r_i, (dr, tr) in enumerate(zip(dec_rows, tgt_rows)):
                    dec_t[r_i, :len(dr)] = torch.tensor(dr, dtype=torch.long, device=device)
                    tgt_t[r_i, :len(tr)] = torch.tensor(tr, dtype=torch.long, device=device)
                logits = dec_model(dec_t, mem=None)
                log_p = torch.log_softmax(logits.float(), dim=-1)
                tok_lp = log_p.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1).cpu().numpy()
                for r_i, s in enumerate(batch_smi):
                    L = lens[r_i]
                    valid_lps = tok_lp[r_i, :L]
                    _lm_score_cache[s] = (
                        float(valid_lps.mean()) if L > 0 else -10.0,
                        max(float(valid_lps.min()), -8.0) / 8.0 if L > 0 else -1.0,
                    )

    n_scored = 0
    for m, pool in pools.items():
        if not pool:
            continue
        items = [(ik, e) for ik, e in pool.items() if float(e.get("votes", 1.0)) > 0.0]
        if not items:
            continue
        N = len(items)
        nm = float(neutral_by_mol.get(m, 0.0) or 0.0)
        vmax = max((float(e["votes"]) for _, e in items), default=1.0)
        tf_pmax = max((float(e.get("tf_prob_mean", 0.0)) for _, e in items), default=0.0)
        tf_pmax = max(tf_pmax, 1e-6)
        dms = np.array([abs(float(e["mass"]) - nm) if nm > 0 else 0.0 for _, e in items], dtype=np.float64)
        mm_mask = dms <= cfg.mass_tol_da
        if not np.any(mm_mask):
            mm_mask = np.ones(N, dtype=bool)

        post_w = np.zeros(N, dtype=np.float64)
        fps, scafs = [], []
        lm_m_arr = np.zeros(N, dtype=np.float64)
        lm_min_arr = np.zeros(N, dtype=np.float64)
        for i, (ik, e) in enumerate(items):
            smi = e["smiles"]
            fp_i, sc_i = _get_fp_and_scaf(smi)
            fps.append(fp_i)
            scafs.append(sc_i)
            lm_m, lm_mn = _lm_score_cache.get(smi, (-0.5, -0.5))
            lm_m_arr[i] = lm_m
            lm_min_arr[i] = lm_mn
            if mm_mask[i]:
                v_rel = float(e["votes"]) / vmax
                tf_p = float(e.get("tf_prob_mean", 0.0)) / tf_pmax if "tf_prob_mean" in e else 0.0
                post_w[i] = max(1e-4, 0.5 * v_rel + 0.5 * tf_p)
        w_sum = post_w.sum()
        if w_sum > 0:
            post_w /= w_sum

        mbr_tan = np.zeros(N, dtype=np.float64)
        mbr_scaf = np.zeros(N, dtype=np.float64)
        mm_indices = np.flatnonzero(mm_mask)
        for i in range(N):
            fp_i = fps[i]
            sc_i = scafs[i]
            if fp_i is None:
                continue
            tan_acc = 0.0
            scaf_acc = 0.0
            for j in mm_indices:
                if fps[j] is None:
                    continue
                wj = post_w[j]
                sim_ij = 1.0 if i == j else DataStructs.TanimotoSimilarity(fp_i, fps[j])
                tan_acc += wj * sim_ij
                if sc_i and sc_i == scafs[j]:
                    scaf_acc += wj
            mbr_tan[i] = tan_acc
            mbr_scaf[i] = scaf_acc

        mbr_tan_max = float(mbr_tan[mm_mask].max()) if np.any(mm_mask) else 1.0
        mbr_tan_rel = mbr_tan / max(mbr_tan_max, 1e-4)
        lm_m_max = float(lm_m_arr[mm_mask].max()) if np.any(mm_mask) else float(lm_m_arr.max())
        lm_min_max = float(lm_min_arr[mm_mask].max()) if np.any(mm_mask) else float(lm_min_arr.max())
        lm_m_rel = np.clip(lm_m_arr - lm_m_max, -3.0, 0.0)
        lm_min_rel = np.clip(lm_min_arr - lm_min_max, -3.0, 0.0)
        unc_gate = max(0.25, 1.0 - 0.65 * float(max((e.get("tf_prob_mean", 0.0) for _, e in items), default=0.0)))

        for i, (ik, e) in enumerate(items):
            e["lm_mean_rel"] = float(lm_m_rel[i])
            e["lm_min_rel"] = float(lm_min_rel[i])
            e["mbr_tan_rel"] = float(mbr_tan_rel[i])
            e["mbr_scaf"] = float(mbr_scaf[i])
            e["unc_gate"] = unc_gate
            n_scored += 1
    return n_scored


# ==============================================================================
# Multi-Scale 6,311-Bit Neural Substructure Predictor (exp13_neural_substructure_fp_head)
# ==============================================================================
_FP6311_DIM = 6311  # 2048 (Morgan r=2) + 2048 (Morgan r=3) + 2048 (RDKit Path<=6) + 167 (MACCS)
_FP6311_PACKED_BYTES = 789
_fp6311_packed_cache: Dict[str, np.ndarray] = {}


def compute_packed_fp_6311(smi: str) -> np.ndarray:
    """Computes packed uint8 array (789 bytes = 6,311 bits) of multi-scale 2D substructures."""
    if not smi:
        return np.zeros(_FP6311_PACKED_BYTES, dtype=np.uint8)
    if smi in _fp6311_packed_cache:
        return _fp6311_packed_cache[smi]
    res = np.zeros(_FP6311_PACKED_BYTES, dtype=np.uint8)
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            b1 = np.zeros(2048, dtype=np.uint8)
            b2 = np.zeros(2048, dtype=np.uint8)
            b3 = np.zeros(2048, dtype=np.uint8)
            b4 = np.zeros(167, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048), b1)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=2048), b2)
            DataStructs.ConvertToNumpyArray(Chem.RDKFingerprint(mol, maxPath=6, fpSize=2048), b3)
            DataStructs.ConvertToNumpyArray(rdMolDescriptors.GetMACCSKeysFingerprint(mol), b4)
            res = np.packbits(np.concatenate([b1, b2, b3, b4]))
    except Exception:
        pass
    if len(_fp6311_packed_cache) > 120_000:
        _fp6311_packed_cache.clear()
    _fp6311_packed_cache[smi] = res
    return res


def _compute_packed_fp_6311_worker(smi: str) -> Tuple[str, np.ndarray]:
    RDLogger.DisableLog("rdApp.*")
    return smi, compute_packed_fp_6311(smi)


def merge_molecule_peaks(
    mzs_list: List[np.ndarray],
    ints_list: List[np.ndarray],
    merge_tol_da: float = 0.005,
    max_peaks: int = 128,
    min_rel_int: float = 0.002,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collapses multiple MS2 spectra of a molecule into a single multi-energy pseudo-spectrum within 5 mDa."""
    all_m, all_i = [], []
    for mz, it in zip(mzs_list, ints_list):
        mz_a = np.asarray(mz, dtype=np.float32).ravel()
        it_a = np.asarray(it, dtype=np.float32).ravel()
        ok = np.isfinite(mz_a) & np.isfinite(it_a) & (it_a > 0.0) & (mz_a > 0.0)
        if np.any(ok):
            mz_ok = mz_a[ok]
            it_ok = it_a[ok]
            mx = float(it_ok.max())
            if mx > 0.0:
                all_m.append(mz_ok)
                all_i.append(it_ok / mx)
    if not all_m:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    cat_m = np.concatenate(all_m)
    cat_i = np.concatenate(all_i)
    order = np.argsort(cat_m)
    cat_m, cat_i = cat_m[order], cat_i[order]

    out_m, out_i = [], []
    cur_m = float(cat_m[0])
    cur_w = float(cat_i[0])
    cur_max = float(cat_i[0])
    for idx in range(1, len(cat_m)):
        m_v = float(cat_m[idx])
        i_v = float(cat_i[idx])
        if m_v - cur_m <= merge_tol_da:
            tot_w = cur_w + i_v
            cur_m = (cur_m * cur_w + m_v * i_v) / max(tot_w, 1e-8)
            cur_w = tot_w
            if i_v > cur_max:
                cur_max = i_v
        else:
            out_m.append(cur_m)
            out_i.append(cur_max)
            cur_m = m_v
            cur_w = i_v
            cur_max = i_v
    out_m.append(cur_m)
    out_i.append(cur_max)

    m_arr = np.asarray(out_m, dtype=np.float32)
    i_arr = np.asarray(out_i, dtype=np.float32)
    mx_f = float(i_arr.max()) if len(i_arr) > 0 else 1.0
    if mx_f > 0.0:
        i_arr = i_arr / mx_f
    keep = i_arr >= min_rel_int
    if int(keep.sum()) >= 8:
        m_arr, i_arr = m_arr[keep], i_arr[keep]
    if len(m_arr) > max_peaks:
        top_idx = np.argpartition(i_arr, -max_peaks)[-max_peaks:]
        top_idx = top_idx[np.argsort(m_arr[top_idx])]
        m_arr, i_arr = m_arr[top_idx], i_arr[top_idx]
    mx_f2 = float(i_arr.max()) if len(i_arr) > 0 else 1.0
    if mx_f2 > 0.0:
        i_arr = i_arr / mx_f2
    return m_arr, i_arr


class SpectralSubstructureFPNet(nn.Module):
    """Cloned Pairwise Spectral Encoder + 4-Query Attentive Pooler + Residual SwiGLU MLP predicting 2D substructures."""

    def __init__(
        self,
        base_model: SpectralSmilesTransformer,
        active_bit_idx: np.ndarray,
        prior_logits: np.ndarray,
        pos_weights: np.ndarray,
        hidden_dim: int = 1536,
        n_queries: int = 4,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.d_model = base_model.d_model
        self.n_prec_tokens = base_model.n_prec_tokens
        self.n_queries = n_queries

        # Clone the spectral encoder backbone from base_model (stripping decoders to save memory).
        # Use __dict__ / _modules pop + object.__setattr__ so Python list _aux_decoder_list never registers as an nn.Module child.
        orig_aux_dict = base_model.__dict__.pop("_aux_decoder_list", None)
        orig_aux_mod = base_model._modules.pop("_aux_decoder_list", None)
        orig_dec_mod = base_model._modules.pop("smiles_decoder", None)
        try:
            self.spec_backbone = copy.deepcopy(base_model)
        finally:
            if orig_dec_mod is not None:
                base_model._modules["smiles_decoder"] = orig_dec_mod
            if orig_aux_mod is not None:
                base_model._modules["_aux_decoder_list"] = orig_aux_mod
            if orig_aux_dict is not None:
                object.__setattr__(base_model, "_aux_decoder_list", orig_aux_dict)
        self.spec_backbone.smiles_decoder = nn.Identity()
        object.__setattr__(self.spec_backbone, "_aux_decoder_list", [])

        self.register_buffer("active_bit_idx", torch.as_tensor(active_bit_idx, dtype=torch.long))
        self.register_buffer("prior_logits", torch.as_tensor(prior_logits, dtype=torch.float32))
        self.register_buffer("pos_weights", torch.as_tensor(pos_weights, dtype=torch.float32))

        n_out = len(active_bit_idx)
        in_pool_dim = (2 + n_queries) * self.d_model
        self.attn_pool_q = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.SiLU(),
            nn.Linear(self.d_model // 2, n_queries),
        )
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_pool_dim),
            nn.Linear(in_pool_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_head = nn.Linear(hidden_dim, n_out)
        with torch.no_grad():
            nn.init.normal_(self.out_head.weight, std=0.01)
            self.out_head.bias.copy_(torch.as_tensor(prior_logits, dtype=torch.float32))

    def forward(self, features: torch.Tensor, mzs: torch.Tensor, ints: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        memory, mask = self.spec_backbone.encode(features, mzs, ints, lengths)
        prec_pool = memory[:, :self.n_prec_tokens, :].mean(dim=1)
        valid_f = (~mask).unsqueeze(-1).float()
        mean_pool = (memory * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        q_logits = self.attn_pool_q(memory).masked_fill(mask.unsqueeze(-1), -1e4)
        q_weights = torch.softmax(q_logits, dim=1)
        attn_pool = torch.einsum("bsk,bsd->bkd", q_weights, memory).reshape(memory.shape[0], self.n_queries * self.d_model)
        h_in = torch.cat([prec_pool, mean_pool, attn_pool], dim=-1)
        h = self.in_proj(h_in)
        h = h + self.res_block(h)
        return self.out_head(self.out_norm(h))


class SubstructureFPDataset(Dataset):
    """Dataset yielding (features, mzs, ints, packed_fp6311) for both single spectra and merged multi-spectra."""

    def __init__(
        self,
        indices: np.ndarray,
        features: np.ndarray,
        offsets: np.ndarray,
        lengths: np.ndarray,
        mzs: np.ndarray,
        ints: np.ndarray,
        smiles_arr: np.ndarray,
        smi_to_packed_fp: Dict[str, np.ndarray],
        feature_idx: List[int],
        scaler: RobustFeatureScaler,
        ce_override: Optional[np.ndarray] = None,
        max_peaks: int = 128,
        min_peak_rel_int: float = 0.002,
        min_keep_peaks: int = 8,
        merged_items: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
    ):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.features = features
        self.offsets = offsets
        self.lengths = lengths
        self.mzs = mzs
        self.ints = ints
        self.smiles_arr = smiles_arr
        self.smi_to_packed_fp = smi_to_packed_fp
        self.feature_idx = feature_idx
        self.scaler = scaler
        self.ce_override = ce_override
        self.max_peaks = max_peaks
        self.min_peak_rel_int = min_peak_rel_int
        self.min_keep_peaks = min_keep_peaks
        self.merged_items = merged_items or []

    def __len__(self) -> int:
        return len(self.indices) + len(self.merged_items)

    def __getitem__(self, i: int):
        if i >= len(self.indices):
            f_scaled, m_arr, i_arr, p_fp = self.merged_items[i - len(self.indices)]
            return f_scaled, m_arr, i_arr, len(m_arr), p_fp
        r = int(self.indices[i])
        raw_f = np.nan_to_num(np.array(self.features[r], dtype=np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
        if self.ce_override is not None:
            ce_v = float(self.ce_override[r])
            if math.isfinite(ce_v) and ce_v > 0.0:
                raw_f[2] = ce_v
        if not math.isfinite(float(raw_f[2])) or float(raw_f[2]) <= 0.0:
            raw_f[2] = 35.0
        f_scaled = self.scaler.transform(raw_f[self.feature_idx])
        a = int(self.offsets[r])
        b = a + int(self.lengths[r])
        m_arr, i_arr = clean_peaks(
            self.mzs[a:b], self.ints[a:b],
            max_peaks=self.max_peaks, rel_floor=self.min_peak_rel_int,
        )
        smi = str(self.smiles_arr[r])
        p_fp = self.smi_to_packed_fp.get(smi)
        if p_fp is None:
            p_fp = compute_packed_fp_6311(smi)
        return f_scaled, m_arr, i_arr, len(m_arr), p_fp


def collate_substructure_fp_batch(batch):
    B = len(batch)
    F_dim = len(batch[0][0])
    raw_max_K = max(max(item[3] for item in batch), 1)
    max_K = max(4, ((raw_max_K + 4 + 7) // 8) * 8 - 4)
    feats = torch.zeros(B, F_dim, dtype=torch.float32)
    mzs = torch.zeros(B, max_K, dtype=torch.float32)
    ints = torch.zeros(B, max_K, dtype=torch.float32)
    lengths = torch.zeros(B, dtype=torch.long)
    packed = np.empty((B, _FP6311_PACKED_BYTES), dtype=np.uint8)
    for i, (f_s, m_a, i_a, k_len, p_fp) in enumerate(batch):
        feats[i] = torch.from_numpy(f_s)
        if k_len > 0:
            mzs[i, :k_len] = torch.from_numpy(m_a)
            ints[i, :k_len] = torch.from_numpy(i_a)
        lengths[i] = max(k_len, 1)
        packed[i] = p_fp
    unpacked = np.unpackbits(packed, axis=1)[:, :_FP6311_DIM]
    return feats, mzs, ints, lengths, torch.from_numpy(unpacked)


def train_substructure_fp_net(
    raw_model: SpectralSmilesTransformer,
    full_train_idx: np.ndarray,
    val_eval_rows: np.ndarray,
    lib_arr: np.ndarray,
    train_features_mmap: np.ndarray,
    train_offsets: np.ndarray,
    train_lengths: np.ndarray,
    train_mzs: np.ndarray,
    train_ints: np.ndarray,
    smiles_arr: np.ndarray,
    key_arr: np.ndarray,
    feature_scaler: RobustFeatureScaler,
    train_ce_resolved: Optional[np.ndarray],
    data_dir: Path,
    out_dir: Path,
    cfg: S2SConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> SpectralSubstructureFPNet:
    """Builds 6,311-bit multi-scale fingerprints, constructs single + merged pseudo-spectra, and trains SpectralSubstructureFPNet."""
    t0 = time.time()
    fp_cache_path = data_dir / "fp6311_packed_cache_v1.pkl"

    # 1. Group full_train_idx by molecule_id; keep 100% of non-enveda-180 molecules + up to 45,000 enveda-180 molecules
    mol_to_all_rows: Dict[str, List[int]] = {}
    for r in full_train_idx:
        mol_to_all_rows.setdefault(str(key_arr[r]), []).append(int(r))
    non_e180_mols = [k for k, rl in mol_to_all_rows.items() if str(lib_arr[rl[0]]) != "enveda-180"]
    e180_mols = [k for k, rl in mol_to_all_rows.items() if str(lib_arr[rl[0]]) == "enveda-180"]
    if len(e180_mols) > 45000:
        rng_m = np.random.default_rng(cfg.seed)
        e180_mols = [e180_mols[i] for i in np.sort(rng_m.choice(len(e180_mols), 45000, replace=False))]
    selected_mols = non_e180_mols + e180_mols
    mol_to_fit_rows = {k: mol_to_all_rows[k][:4] for k in selected_mols}
    selected_train_rows = np.array([r for rl in mol_to_fit_rows.values() for r in rl], dtype=np.int64)

    all_needed_rows = np.unique(np.concatenate([selected_train_rows, val_eval_rows]))
    unique_fit_smis = sorted(set(str(smiles_arr[r]) for r in selected_train_rows if smiles_arr[r]))
    all_needed_smis = sorted(set(str(smiles_arr[r]) for r in all_needed_rows if smiles_arr[r]))
    smi_to_packed: Dict[str, np.ndarray] = {}
    if fp_cache_path.exists():
        try:
            smi_to_packed = pickle.load(open(fp_cache_path, "rb"))
        except Exception:
            smi_to_packed = {}
    missing_smis = [s for s in all_needed_smis if s not in smi_to_packed]
    if missing_smis:
        log(f"[SubstructureFPNet] computing 6,311-bit multi-scale fingerprints for {len(missing_smis):,} unique molecules ...")
        with Pool(processes=min(8, os.cpu_count() or 4)) as pool:
            for s, p_arr in pool.imap_unordered(_compute_packed_fp_6311_worker, missing_smis, chunksize=512):
                smi_to_packed[s] = p_arr
        try:
            pickle.dump(smi_to_packed, open(fp_cache_path, "wb"))
        except Exception:
            pass
    for s, p_arr in smi_to_packed.items():
        if len(_fp6311_packed_cache) < 120_000:
            _fp6311_packed_cache[s] = p_arr

    # Determine informative active substructure bits strictly from unique training molecules
    sample_smis = unique_fit_smis[:min(len(unique_fit_smis), 30000)]
    sample_packed = np.stack([smi_to_packed[s] for s in sample_smis], axis=0)
    sample_unpacked = np.unpackbits(sample_packed, axis=1)[:, :_FP6311_DIM].astype(np.float32)
    bit_freq = sample_unpacked.mean(axis=0)
    active_bit_idx = np.flatnonzero((bit_freq >= 0.0015) & (bit_freq <= 0.9985)).astype(np.int64)
    p_act = np.clip(bit_freq[active_bit_idx], 0.0015, 0.9985)
    pos_weights = np.clip(np.sqrt((1.0 - p_act) / p_act), 1.0, 5.0).astype(np.float32)
    prior_logits = np.log(p_act / (1.0 - p_act)).astype(np.float32)
    log(f"[SubstructureFPNet] selected {len(active_bit_idx):,} / {_FP6311_DIM:,} active substructure bits "
        f"across {len(unique_fit_smis):,} training molecules (mean freq={float(p_act.mean()):.4f}) in {time.time() - t0:.1f}s")

    # Build molecule-balanced single-spectrum rows + merged multi-spectrum training examples
    t_m = time.time()
    balanced_single_rows: List[int] = []
    merged_train_items = []
    for ik14, r_list in mol_to_fit_rows.items():
        r_single = r_list[:3]
        balanced_single_rows.extend(r_single)
        if str(lib_arr[r_list[0]]) != "enveda-180":
            balanced_single_rows.extend(r_single[:2])
        if len(r_list) < 2:
            continue
        r_sub = r_list[:4]
        mzs_l, ints_l, feats_l = [], [], []
        for r in r_sub:
            a_i = int(train_offsets[r])
            b_i = a_i + int(train_lengths[r])
            if b_i > a_i:
                mzs_l.append(train_mzs[a_i:b_i])
                ints_l.append(train_ints[a_i:b_i])
                rf = np.nan_to_num(np.array(train_features_mmap[r], dtype=np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
                if train_ce_resolved is not None:
                    ce_v = float(train_ce_resolved[r])
                    if math.isfinite(ce_v) and ce_v > 0.0:
                        rf[2] = ce_v
                if not math.isfinite(float(rf[2])) or float(rf[2]) <= 0.0:
                    rf[2] = 35.0
                feats_l.append(rf)
        if len(mzs_l) >= 2:
            m_merged, i_merged = merge_molecule_peaks(mzs_l, ints_l, merge_tol_da=0.005, max_peaks=cfg.max_peaks)
            if len(m_merged) >= 4:
                mean_raw_f = np.mean(np.stack(feats_l, axis=0), axis=0)
                f_scaled = feature_scaler.transform(mean_raw_f[cfg.feature_idx])
                smi0 = str(smiles_arr[r_sub[0]])
                p_fp = smi_to_packed.get(smi0)
                if p_fp is not None:
                    merged_train_items.append((f_scaled, m_merged, i_merged, p_fp))
                    if str(lib_arr[r_sub[0]]) != "enveda-180":
                        merged_train_items.append((f_scaled, m_merged, i_merged, p_fp))
    balanced_single_arr = np.asarray(balanced_single_rows, dtype=np.int64)
    log(f"[SubstructureFPNet] built {len(balanced_single_arr):,} molecule-balanced single spectra + "
        f"{len(merged_train_items):,} merged pseudo-spectra in {time.time() - t_m:.1f}s")

    fp_net = SpectralSubstructureFPNet(
        base_model=raw_model,
        active_bit_idx=active_bit_idx,
        prior_logits=prior_logits,
        pos_weights=pos_weights,
        hidden_dim=1536,
        n_queries=4,
        dropout=0.10,
    ).to(device)

    # Freeze lower 3 encoder layers; unfreeze top 3 encoder layers + encoder_norm + FP head
    for p in fp_net.spec_backbone.parameters():
        p.requires_grad = False
    for i_l, layer in enumerate(fp_net.spec_backbone.encoder_layers):
        if i_l >= max(0, len(fp_net.spec_backbone.encoder_layers) - 3):
            for p in layer.parameters():
                p.requires_grad = True
    for p in fp_net.spec_backbone.encoder_norm.parameters():
        p.requires_grad = True
    fp_net.spec_backbone.layer_pair_scale.requires_grad = True
    fp_net.spec_backbone.int_key_scale.requires_grad = True

    enc_params = [p for n, p in fp_net.named_parameters() if p.requires_grad and n.startswith("spec_backbone.")]
    head_params = [p for n, p in fp_net.named_parameters() if p.requires_grad and not n.startswith("spec_backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": float(cfg.fp_head_lr), "weight_decay": 1e-2},
            {"params": enc_params, "lr": float(cfg.fp_enc_lr), "weight_decay": 1e-2},
        ],
        betas=(0.9, 0.95),
    )

    train_fp_ds = SubstructureFPDataset(
        indices=balanced_single_arr,
        features=train_features_mmap,
        offsets=train_offsets,
        lengths=train_lengths,
        mzs=train_mzs,
        ints=train_ints,
        smiles_arr=smiles_arr,
        smi_to_packed_fp=smi_to_packed,
        feature_idx=cfg.feature_idx,
        scaler=feature_scaler,
        ce_override=train_ce_resolved,
        max_peaks=cfg.max_peaks,
        min_peak_rel_int=cfg.min_peak_rel_int,
        min_keep_peaks=cfg.min_keep_peaks,
        merged_items=merged_train_items,
    )
    val_fp_ds = SubstructureFPDataset(
        indices=val_eval_rows[:min(len(val_eval_rows), 2048)],
        features=train_features_mmap,
        offsets=train_offsets,
        lengths=train_lengths,
        mzs=train_mzs,
        ints=train_ints,
        smiles_arr=smiles_arr,
        smi_to_packed_fp=smi_to_packed,
        feature_idx=cfg.feature_idx,
        scaler=feature_scaler,
        ce_override=train_ce_resolved,
        max_peaks=cfg.max_peaks,
        min_peak_rel_int=cfg.min_peak_rel_int,
        min_keep_peaks=cfg.min_keep_peaks,
    )
    train_fp_loader = DataLoader(
        train_fp_ds, batch_size=int(cfg.fp_head_batch_size), shuffle=True,
        num_workers=2, pin_memory=True, collate_fn=collate_substructure_fp_batch, drop_last=True,
    )
    val_fp_loader = DataLoader(
        val_fp_ds, batch_size=int(cfg.fp_head_batch_size), shuffle=False,
        num_workers=2, pin_memory=True, collate_fn=collate_substructure_fp_batch,
    )

    n_epochs = max(1, int(cfg.fp_head_epochs))
    total_steps = n_epochs * len(train_fp_loader)
    warmup_steps = max(10, int(0.06 * total_steps))
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: (
            float(step + 1) / float(warmup_steps)
            if step < warmup_steps
            else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        ),
    )

    act_idx_t = fp_net.active_bit_idx
    pos_w_t = fp_net.pos_weights
    log_pos_w_t = torch.log(pos_w_t)
    best_val_metric = -1.0
    best_fp_state = None
    for ep in range(1, n_epochs + 1):
        t_ep = time.time()
        fp_net.train()
        loss_sum = 0.0
        n_b = 0
        for feats, mzs, ints, lengths, full_bits in train_fp_loader:
            feats = feats.to(device, non_blocking=True)
            mzs = mzs.to(device, non_blocking=True)
            ints = ints.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            targets = full_bits.to(device, non_blocking=True).index_select(1, act_idx_t).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                logits = fp_net(feats, mzs, ints, lengths)
                bce_loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_w_t)
                probs_cal = torch.sigmoid(logits - log_pos_w_t)
                dot = (targets * probs_cal).sum(dim=-1)
                denom = torch.sqrt(targets.sum(dim=-1).clamp(min=1.0) * (probs_cal * probs_cal).sum(dim=-1).clamp(min=1e-4))
                cos_loss = (1.0 - dot / denom).mean()
                tan_loss = (1.0 - dot / (targets.sum(dim=-1) + probs_cal.sum(dim=-1) - dot + 1e-4)).mean()
                loss = bce_loss + 0.25 * cos_loss + 0.25 * tan_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fp_net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())
            n_b += 1

        # Evaluate calibrated soft Tanimoto & cosine on unseen val_novel spectra
        fp_net.eval()
        val_cos_l, val_tan_l = [], []
        with torch.no_grad():
            for feats, mzs, ints, lengths, full_bits in val_fp_loader:
                feats = feats.to(device)
                mzs = mzs.to(device)
                ints = ints.to(device)
                lengths = lengths.to(device)
                targets = full_bits.to(device).index_select(1, act_idx_t).float()
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    logits = fp_net(feats, mzs, ints, lengths)
                probs = torch.sigmoid(logits.float() - log_pos_w_t)
                dot = (targets * probs).sum(dim=-1)
                c_sim = dot / torch.sqrt(targets.sum(dim=-1).clamp(min=1.0) * (probs * probs).sum(dim=-1).clamp(min=1e-4))
                t_sim = dot / (targets.sum(dim=-1) + probs.sum(dim=-1) - dot + 1e-4)
                val_cos_l.append(c_sim.cpu().numpy())
                val_tan_l.append(t_sim.cpu().numpy())
        v_cos = float(np.concatenate(val_cos_l).mean()) if val_cos_l else 0.0
        v_tan = float(np.concatenate(val_tan_l).mean()) if val_tan_l else 0.0
        val_m = 0.5 * (v_cos + v_tan)
        if val_m > best_val_metric:
            best_val_metric = val_m
            best_fp_state = {k: v.detach().cpu().clone() for k, v in fp_net.state_dict().items()}
        log(f"[SubstructureFPNet] Epoch {ep}/{n_epochs} | train_loss={loss_sum / max(n_b, 1):.4f} | "
            f"val_novel_cos={v_cos:.4f} | val_novel_soft_tanimoto={v_tan:.4f} | {time.time() - t_ep:.1f}s")

    if best_fp_state is not None:
        fp_net.load_state_dict(best_fp_state)

    try:
        torch.save(
            {
                "state_dict": fp_net.state_dict(),
                "active_bit_idx": active_bit_idx,
                "prior_logits": prior_logits,
                "pos_weights": pos_weights,
            },
            out_dir / "substructure_fpnet.pt",
        )
    except Exception as e_s:
        log(f"[SubstructureFPNet] warn: could not save checkpoint: {e_s!r}")

    fp_net.eval()
    return fp_net


def apply_pool_fp_mode(pools: Dict[Any, Dict[str, dict]], fp_mode: str = "fp_unc_gated") -> None:
    """Selects which neural substructure fingerprint score view is mapped into e['fp_score'] for rank_pool."""
    for _, pool in pools.items():
        for _, e in pool.items():
            ug = float(e.get("unc_gate", 1.0))
            if fp_mode == "fp_raw":
                e["fp_score"] = float(e.get("fp_comb_raw", 0.0))
            elif fp_mode == "fp_pool_gap":
                e["fp_score"] = float(e.get("fp_pool_rel", 0.0))
            elif fp_mode == "fp_iso_gap":
                e["fp_score"] = float(e.get("fp_iso_gap", 0.0))
            elif fp_mode == "fp_iso_z":
                e["fp_score"] = float(e.get("fp_iso_z", 0.0))
            elif fp_mode == "fp_hybrid":
                e["fp_score"] = (
                    0.35 * float(e.get("fp_pool_rel", 0.0))
                    + 0.40 * float(e.get("fp_iso_gap", 0.0))
                    + 0.25 * float(e.get("fp_iso_z", 0.0))
                )
            elif fp_mode == "fp_unc_iso":
                e["fp_score"] = ug * (
                    0.50 * float(e.get("fp_iso_gap", 0.0))
                    + 0.50 * float(e.get("fp_iso_z", 0.0))
                )
            elif fp_mode == "fp_unc_gated":
                e["fp_score"] = ug * (
                    0.35 * float(e.get("fp_pool_rel", 0.0))
                    + 0.40 * float(e.get("fp_iso_gap", 0.0))
                    + 0.25 * float(e.get("fp_iso_z", 0.0))
                )
            else:
                e["fp_score"] = ug * (
                    0.35 * float(e.get("fp_pool_rel", 0.0))
                    + 0.40 * float(e.get("fp_iso_gap", 0.0))
                    + 0.25 * float(e.get("fp_iso_z", 0.0))
                )


def score_pools_substructure_fp(
    fp_net: SpectralSubstructureFPNet,
    pools: Dict[Any, Dict[str, dict]],
    rows: np.ndarray,
    row_mols: np.ndarray,
    mzs_flat: np.ndarray,
    ints_flat: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    features_mmap: np.ndarray,
    feature_scaler: RobustFeatureScaler,
    ce_override: Optional[np.ndarray],
    neutral_by_mol: Dict[Any, float],
    cfg: S2SConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> int:
    """Scores every de-novo generated candidate using single-spectrum + merged pseudo-spectrum SubstructureFPNet predictions."""
    fp_net.eval()
    mol_to_rows: Dict[Any, List[int]] = {}
    for r, m in zip(rows, row_mols):
        mol_to_rows.setdefault(m, []).append(int(r))

    active_idx_np = fp_net.active_bit_idx.detach().cpu().numpy()
    prior_logits_np = fp_net.prior_logits.detach().cpu().numpy()
    pos_weights_np = fp_net.pos_weights.detach().cpu().numpy()
    log_pos_w_np = np.log(np.maximum(pos_weights_np, 1.0))
    n_scored = 0

    with torch.no_grad():
        for m, pool in pools.items():
            if not pool:
                continue
            m_rows = mol_to_rows.get(m, [])
            if not m_rows:
                continue
            nm = float(neutral_by_mol.get(m, 0.0) or 0.0)

            # Build single-spectrum items + merged multi-spectrum item for molecule m
            spec_items = []
            mzs_l, ints_l, raw_f_l = [], [], []
            for r in m_rows:
                a_i = int(offsets[r])
                b_i = a_i + int(lengths[r])
                if b_i <= a_i:
                    continue
                rf = np.nan_to_num(np.array(features_mmap[r], dtype=np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
                if ce_override is not None:
                    ce_v = float(ce_override[r])
                    if math.isfinite(ce_v) and ce_v > 0.0:
                        rf[2] = ce_v
                if not math.isfinite(float(rf[2])) or float(rf[2]) <= 0.0:
                    rf[2] = 35.0
                f_sc = feature_scaler.transform(rf[cfg.feature_idx])
                m_a, i_a = clean_peaks(
                    mzs_flat[a_i:b_i], ints_flat[a_i:b_i],
                    max_peaks=cfg.max_peaks, rel_floor=cfg.min_peak_rel_int,
                )
                if len(m_a) > 0:
                    spec_items.append((f_sc, m_a, i_a))
                    mzs_l.append(mzs_flat[a_i:b_i])
                    ints_l.append(ints_flat[a_i:b_i])
                    raw_f_l.append(rf)
            if not spec_items:
                continue

            has_merged = False
            if len(mzs_l) >= 2:
                m_mer, i_mer = merge_molecule_peaks(mzs_l, ints_l, merge_tol_da=0.005, max_peaks=cfg.max_peaks)
                if len(m_mer) >= 4:
                    mean_rf = np.mean(np.stack(raw_f_l, axis=0), axis=0)
                    f_mer = feature_scaler.transform(mean_rf[cfg.feature_idx])
                    spec_items.append((f_mer, m_mer, i_mer))
                    has_merged = True

            B_s = len(spec_items)
            F_d = len(spec_items[0][0])
            max_K = max(len(x[1]) for x in spec_items)
            feats_t = torch.zeros(B_s, F_d, dtype=torch.float32, device=device)
            mzs_t = torch.zeros(B_s, max_K, dtype=torch.float32, device=device)
            ints_t = torch.zeros(B_s, max_K, dtype=torch.float32, device=device)
            lens_t = torch.zeros(B_s, dtype=torch.long, device=device)
            for idx_s, (f_s, m_s, i_s) in enumerate(spec_items):
                k_l = len(m_s)
                feats_t[idx_s] = torch.from_numpy(f_s).to(device)
                mzs_t[idx_s, :k_l] = torch.from_numpy(m_s).to(device)
                ints_t[idx_s, :k_l] = torch.from_numpy(i_s).to(device)
                lens_t[idx_s] = k_l

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                logits_all = fp_net(feats_t, mzs_t, ints_t, lens_t).float().cpu().numpy()

            if has_merged and B_s >= 2:
                z_single = logits_all[:-1].mean(axis=0)
                z_merged = logits_all[-1]
                z_mol = 0.60 * z_single + 0.40 * z_merged
            else:
                z_mol = logits_all.mean(axis=0)

            z_cal = z_mol - log_pos_w_np
            p_cal = 1.0 / (1.0 + np.exp(-np.clip(z_cal, -20.0, 20.0)))
            pmi_vec = np.clip(z_cal - prior_logits_np, -6.0, 6.0)
            p_norm2 = float(np.sum(p_cal * p_cal))
            p_sum1 = float(np.sum(p_cal))

            form_groups: Dict[str, List[dict]] = {}
            on_mass_entries: List[dict] = []
            for ik, e in pool.items():
                if nm > 0 and abs(e["mass"] - nm) > cfg.mass_tol_da:
                    e["fp_dot_norm"] = 0.0
                    e["fp_cos_prob"] = 0.0
                    e["fp_tan_prob"] = 0.0
                    e["fp_comb_raw"] = 0.0
                    e["fp_iso_gap"] = 0.0
                    e["fp_iso_z"] = 0.0
                    e["fp_pool_rel"] = 0.0
                    e["fp_score"] = 0.0
                    continue

                packed_c = compute_packed_fp_6311(e["smiles"])
                bits_c = np.unpackbits(packed_c)[:_FP6311_DIM][active_idx_np].astype(np.float32)
                n_on = float(bits_c.sum())
                if n_on <= 0.0:
                    e["fp_dot_norm"] = 0.0
                    e["fp_cos_prob"] = 0.0
                    e["fp_tan_prob"] = 0.0
                else:
                    dot_z = float(np.dot(bits_c, pmi_vec)) / math.sqrt(n_on + 4.0)
                    dot_p = float(np.dot(bits_c, p_cal))
                    cos_p = dot_p / math.sqrt(max(n_on * p_norm2, 1e-6))
                    tan_p = dot_p / max(n_on + p_sum1 - dot_p, 1e-6)
                    e["fp_dot_norm"] = dot_z
                    e["fp_cos_prob"] = cos_p
                    e["fp_tan_prob"] = tan_p
                form_s = str(e.get("mol_formula") or f"m_{round(float(e['mass']), 3)}")
                form_groups.setdefault(form_s, []).append(e)
                on_mass_entries.append(e)
                n_scored += 1

            # Normalize across on-mass pool & within same-formula isomer groups
            if on_mass_entries:
                cos_vals = np.array([float(x["fp_cos_prob"]) for x in on_mass_entries], dtype=np.float64)
                tan_vals = np.array([float(x["fp_tan_prob"]) for x in on_mass_entries], dtype=np.float64)
                dot_vals = np.array([float(x["fp_dot_norm"]) for x in on_mass_entries], dtype=np.float64)
                dot_std = max(float(dot_vals.std()), 0.25)
                dot_scaled = dot_vals / dot_std
                comb_vals = 0.45 * cos_vals + 0.35 * tan_vals + 0.20 * np.tanh(0.5 * dot_scaled)
                max_comb = float(comb_vals.max())
                for idx_e, x in enumerate(on_mass_entries):
                    x["fp_comb_raw"] = float(comb_vals[idx_e])
                    x["fp_pool_rel"] = float(comb_vals[idx_e] - max_comb)

            for form_s, grp in form_groups.items():
                c_arr = np.array([float(x.get("fp_comb_raw", 0.0)) for x in grp], dtype=np.float64)
                max_c = float(c_arr.max()) if len(c_arr) > 0 else 0.0
                if len(grp) >= 2:
                    mean_c = float(c_arr.mean())
                    std_c = max(float(c_arr.std()), 0.015)
                    z_c = np.clip((c_arr - mean_c) / std_c, -2.5, 2.5)
                else:
                    z_c = np.zeros(len(grp), dtype=np.float64)
                for idx_g, x in enumerate(grp):
                    gap_c = float(c_arr[idx_g] - max_c)
                    iso_z_c = float(z_c[idx_g])
                    x["fp_iso_gap"] = gap_c
                    x["fp_iso_z"] = iso_z_c

    apply_pool_fp_mode(pools, getattr(cfg, "fp_mode", "fp_unc_gated"))
    return n_scored


# ==============================================================================
# Generative Mass-Delta Graph Repair & Ring Regioisomer Walk (exp14_generative_mass_delta_repair)
# ==============================================================================
def repair_mass_delta_mol(mol: Chem.Mol, dm: float, target_nm: float, tol_da: float = 0.005, max_out: int = 16) -> List[str]:
    """Generates valence-valid exact-mass repaired SMILES from an off-mass candidate mol (dm = cand_mass - target_nm)."""
    seen = set()
    out: List[str] = []

    def _try_emit(rw):
        if len(out) >= max_out:
            return
        try:
            m_new = rw.GetMol()
            Chem.SanitizeMol(m_new)
            if abs(float(ExactMolWt(m_new)) - target_nm) <= tol_da:
                smi = Chem.MolToSmiles(m_new, canonical=True)
                if smi not in seen and "." not in smi:
                    seen.add(smi)
                    out.append(smi)
        except Exception:
            pass

    # 1. dm ~ +14.01565 Da (-CH2: remove terminal CH3 or contract acyclic CH2)
    if abs(dm - 14.01565) <= 0.012:
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 6 and a.GetDegree() == 1 and a.GetTotalNumHs() == 3:
                rw = Chem.RWMol(mol)
                rw.RemoveAtom(a.GetIdx())
                _try_emit(rw)
            elif a.GetAtomicNum() == 6 and a.GetDegree() == 2 and not a.IsInRing() and a.GetTotalNumHs() == 2:
                nbrs = [x.GetIdx() for x in a.GetNeighbors()]
                if len(nbrs) == 2 and mol.GetBondBetweenAtoms(nbrs[0], nbrs[1]) is None:
                    b0 = mol.GetBondBetweenAtoms(a.GetIdx(), nbrs[0])
                    b1 = mol.GetBondBetweenAtoms(a.GetIdx(), nbrs[1])
                    if b0.GetBondType() == Chem.BondType.SINGLE and b1.GetBondType() == Chem.BondType.SINGLE:
                        rw = Chem.RWMol(mol)
                        rw.AddBond(nbrs[0], nbrs[1], Chem.BondType.SINGLE)
                        rw.RemoveAtom(a.GetIdx())
                        _try_emit(rw)

    # 2. dm ~ -14.01565 Da (+CH2: add methyl to atom with >=1 H)
    elif abs(dm + 14.01565) <= 0.012:
        for a in mol.GetAtoms():
            if a.GetTotalNumHs() >= 1 and a.GetAtomicNum() in (6, 7, 8, 16):
                rw = Chem.RWMol(mol)
                idx = a.GetIdx()
                at_rw = rw.GetAtomWithIdx(idx)
                if at_rw.GetNumExplicitHs() > 0:
                    at_rw.SetNumExplicitHs(at_rw.GetNumExplicitHs() - 1)
                new_c = rw.AddAtom(Chem.Atom(6))
                rw.AddBond(idx, new_c, Chem.BondType.SINGLE)
                _try_emit(rw)

    # 3. dm ~ +15.99491 Da (-O: remove terminal -OH or contract acyclic -O-)
    elif abs(dm - 15.99491) <= 0.012:
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 8 and a.GetDegree() == 1 and a.GetTotalNumHs() == 1:
                rw = Chem.RWMol(mol)
                rw.RemoveAtom(a.GetIdx())
                _try_emit(rw)
            elif a.GetAtomicNum() == 8 and a.GetDegree() == 2 and not a.IsInRing():
                nbrs = [x.GetIdx() for x in a.GetNeighbors()]
                if len(nbrs) == 2 and mol.GetBondBetweenAtoms(nbrs[0], nbrs[1]) is None:
                    rw = Chem.RWMol(mol)
                    rw.AddBond(nbrs[0], nbrs[1], Chem.BondType.SINGLE)
                    rw.RemoveAtom(a.GetIdx())
                    _try_emit(rw)

    # 4. dm ~ -15.99491 Da (+O: hydroxylate C/c with >=1 H)
    elif abs(dm + 15.99491) <= 0.012:
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 6 and a.GetTotalNumHs() >= 1:
                rw = Chem.RWMol(mol)
                idx = a.GetIdx()
                at_rw = rw.GetAtomWithIdx(idx)
                if at_rw.GetNumExplicitHs() > 0:
                    at_rw.SetNumExplicitHs(at_rw.GetNumExplicitHs() - 1)
                new_o = rw.AddAtom(Chem.Atom(8))
                rw.AddBond(idx, new_o, Chem.BondType.SINGLE)
                _try_emit(rw)

    # 5. dm ~ -2.01565 Da (+H2: reduce C=O or non-aromatic C=C to single bond)
    elif abs(dm + 2.01565) <= 0.012:
        for b in mol.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic():
                rw = Chem.RWMol(mol)
                rw.GetBondBetweenAtoms(b.GetBeginAtomIdx(), b.GetEndAtomIdx()).SetBondType(Chem.BondType.SINGLE)
                _try_emit(rw)

    # 6. dm ~ +2.01565 Da (-H2: oxidize CH-OH to C=O or CH-CH to C=C)
    elif abs(dm - 2.01565) <= 0.012:
        for b in mol.GetBonds():
            if b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic():
                u, v = b.GetBeginAtom(), b.GetEndAtom()
                if u.GetTotalNumHs() >= 1 and v.GetTotalNumHs() >= 1:
                    rw = Chem.RWMol(mol)
                    rw.GetBondBetweenAtoms(u.GetIdx(), v.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                    _try_emit(rw)

    # 7. dm ~ -1.97926 Da (-CH2 + O: replace CH3 with OH or CH2 with O)
    elif abs(dm + 1.97926) <= 0.012:
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 6 and not a.GetIsAromatic() and (
                (a.GetDegree() == 1 and a.GetTotalNumHs() == 3) or (a.GetDegree() == 2 and a.GetTotalNumHs() == 2)
            ):
                rw = Chem.RWMol(mol)
                rw.GetAtomWithIdx(a.GetIdx()).SetAtomicNum(8)
                _try_emit(rw)

    # 8. dm ~ +1.97926 Da (+CH2 - O: replace OH with CH3 or -O- with -CH2-)
    elif abs(dm - 1.97926) <= 0.012:
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 8 and not a.GetIsAromatic() and a.GetDegree() in (1, 2):
                rw = Chem.RWMol(mol)
                rw.GetAtomWithIdx(a.GetIdx()).SetAtomicNum(6)
                _try_emit(rw)

    # 9. dm ~ +13.97926 Da (-O + H2: reduce C=O to CH2)
    elif abs(dm - 13.97926) <= 0.012:
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 8 and a.GetDegree() == 1 and a.GetBonds()[0].GetBondType() == Chem.BondType.DOUBLE:
                rw = Chem.RWMol(mol)
                rw.RemoveAtom(a.GetIdx())
                _try_emit(rw)

    # 10. dm ~ -13.97926 Da (+O - H2: oxidize CH2/CH3 to C=O)
    elif abs(dm + 13.97926) <= 0.012:
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 6 and not a.GetIsAromatic() and a.GetTotalNumHs() >= 2:
                rw = Chem.RWMol(mol)
                idx = a.GetIdx()
                new_o = rw.AddAtom(Chem.Atom(8))
                rw.AddBond(idx, new_o, Chem.BondType.DOUBLE)
                _try_emit(rw)

    # 11. dm ~ -0.99525 Da (cH -> n)
    elif abs(dm + 0.99525) <= 0.012:
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 6 and a.GetIsAromatic() and a.GetTotalNumHs() == 1 and a.GetDegree() == 2:
                rw = Chem.RWMol(mol)
                at_rw = rw.GetAtomWithIdx(a.GetIdx())
                at_rw.SetAtomicNum(7)
                at_rw.SetNumExplicitHs(0)
                _try_emit(rw)

    # 12. dm ~ +30.01056 Da (-CH2O: remove -OCH3 -> -H)
    elif abs(dm - 30.01056) <= 0.012:
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 8 and a.GetDegree() == 2 and not a.IsInRing():
                nbrs = list(a.GetNeighbors())
                c_me = [x for x in nbrs if x.GetAtomicNum() == 6 and x.GetDegree() == 1 and x.GetTotalNumHs() == 3]
                if len(c_me) == 1:
                    rw = Chem.RWMol(mol)
                    for idx_rem in sorted([a.GetIdx(), c_me[0].GetIdx()], reverse=True):
                        rw.RemoveAtom(idx_rem)
                    _try_emit(rw)

    # 13. dm ~ -30.01056 Da (+CH2O: add -OCH3 to cH/CH)
    elif abs(dm + 30.01056) <= 0.012:
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 6 and a.GetTotalNumHs() >= 1:
                rw = Chem.RWMol(mol)
                idx = a.GetIdx()
                at_rw = rw.GetAtomWithIdx(idx)
                if at_rw.GetNumExplicitHs() > 0:
                    at_rw.SetNumExplicitHs(at_rw.GetNumExplicitHs() - 1)
                o_idx = rw.AddAtom(Chem.Atom(8))
                c_idx = rw.AddAtom(Chem.Atom(6))
                rw.AddBond(idx, o_idx, Chem.BondType.SINGLE)
                rw.AddBond(o_idx, c_idx, Chem.BondType.SINGLE)
                _try_emit(rw)

    # 14. dm ~ +43.98983 Da (-CO2: decarboxylation -C(=O)OH -> -H)
    elif abs(dm - 43.98983) <= 0.012:
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 6 and a.GetDegree() == 3 and not a.IsInRing():
                o_s = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetAtomicNum() == 8 and nb.GetDegree() == 1]
                if len(o_s) == 2:
                    rw = Chem.RWMol(mol)
                    for idx_rem in sorted([a.GetIdx()] + o_s, reverse=True):
                        rw.RemoveAtom(idx_rem)
                    _try_emit(rw)

    return out


def walk_ring_regioisomers(mol: Chem.Mol, target_nm: float, tol_da: float = 0.005, max_out: int = 16) -> List[str]:
    """Generates on-mass positional regioisomers by walking exocyclic single-bond substituents, swapping ring substituents, and walking ring nitrogens."""
    seen = set()
    out: List[str] = []
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if not (5 <= len(ring) <= 6):
            continue
        ring_set = set(ring)
        exo_subs = []
        free_pos = []
        arom_ch = []
        arom_n = []
        for r_idx in ring:
            ra = mol.GetAtomWithIdx(r_idx)
            exo_nbrs = [nb.GetIdx() for nb in ra.GetNeighbors() if nb.GetIdx() not in ring_set]
            if ra.GetAtomicNum() == 6:
                if len(exo_nbrs) == 0 and ra.GetTotalNumHs() >= 1:
                    free_pos.append(r_idx)
                    if ra.GetIsAromatic() and ra.GetTotalNumHs() == 1 and ra.GetDegree() == 2:
                        arom_ch.append(r_idx)
                elif len(exo_nbrs) == 1:
                    b = mol.GetBondBetweenAtoms(r_idx, exo_nbrs[0])
                    if b.GetBondType() == Chem.BondType.SINGLE and not b.IsInRing():
                        exo_subs.append((r_idx, exo_nbrs[0]))
            elif ra.GetAtomicNum() == 7 and ra.GetIsAromatic() and len(exo_nbrs) == 0 and ra.GetTotalNumHs() == 0 and ra.GetDegree() == 2:
                arom_n.append(r_idx)

        for r_src, exo_idx in exo_subs:
            for r_dst in free_pos:
                if len(out) >= max_out:
                    break
                rw = Chem.RWMol(mol)
                rw.RemoveBond(r_src, exo_idx)
                rw.AddBond(r_dst, exo_idx, Chem.BondType.SINGLE)
                try:
                    m_new = rw.GetMol()
                    Chem.SanitizeMol(m_new)
                    if abs(float(ExactMolWt(m_new)) - target_nm) <= tol_da:
                        smi = Chem.MolToSmiles(m_new, canonical=True)
                        if smi not in seen and "." not in smi:
                            seen.add(smi)
                            out.append(smi)
                except Exception:
                    pass

        for i in range(len(exo_subs)):
            for j in range(i + 1, len(exo_subs)):
                if len(out) >= max_out:
                    break
                r1, ex1 = exo_subs[i]
                r2, ex2 = exo_subs[j]
                rw = Chem.RWMol(mol)
                rw.RemoveBond(r1, ex1)
                rw.RemoveBond(r2, ex2)
                rw.AddBond(r1, ex2, Chem.BondType.SINGLE)
                rw.AddBond(r2, ex1, Chem.BondType.SINGLE)
                try:
                    m_new = rw.GetMol()
                    Chem.SanitizeMol(m_new)
                    if abs(float(ExactMolWt(m_new)) - target_nm) <= tol_da:
                        smi = Chem.MolToSmiles(m_new, canonical=True)
                        if smi not in seen and "." not in smi:
                            seen.add(smi)
                            out.append(smi)
                except Exception:
                    pass

        for n_idx in arom_n:
            for c_idx in arom_ch:
                if len(out) >= max_out:
                    break
                rw = Chem.RWMol(mol)
                rw.GetAtomWithIdx(n_idx).SetAtomicNum(6)
                rw.GetAtomWithIdx(c_idx).SetAtomicNum(7)
                rw.GetAtomWithIdx(c_idx).SetNumExplicitHs(0)
                try:
                    m_new = rw.GetMol()
                    Chem.SanitizeMol(m_new)
                    if abs(float(ExactMolWt(m_new)) - target_nm) <= tol_da:
                        smi = Chem.MolToSmiles(m_new, canonical=True)
                        if smi not in seen and "." not in smi:
                            seen.add(smi)
                            out.append(smi)
                except Exception:
                    pass

    return out


def augment_and_score_repaired_pools(
    gen_model: SpectralSmilesTransformer,
    fp_net: Optional[SpectralSubstructureFPNet],
    pools: Dict[Any, Dict[str, dict]],
    rows: np.ndarray,
    row_mols: np.ndarray,
    mzs_flat: np.ndarray,
    ints_flat: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    features_mmap: np.ndarray,
    adduct_arr: Optional[np.ndarray],
    feature_scaler: RobustFeatureScaler,
    ce_override: Optional[np.ndarray],
    neutral_by_mol: Dict[Any, float],
    smiles_tokenizer: SmilesTokenizer,
    cfg: S2SConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Tuple[int, int]:
    """Synthesizes exact-mass repairs & ring regioisomers from model predictions and scores them with Tri-Policy TF + SubstructureFPNet + 2-Bond Frag Physics + LM/MBR."""
    gen_model.eval()
    if fp_net is not None:
        fp_net.eval()
        active_idx_np = fp_net.active_bit_idx.detach().cpu().numpy()
        prior_logits_np = fp_net.prior_logits.detach().cpu().numpy()
        pos_weights_np = fp_net.pos_weights.detach().cpu().numpy()
        log_pos_w_np = np.log(np.maximum(pos_weights_np, 1.0))
    else:
        active_idx_np = prior_logits_np = pos_weights_np = log_pos_w_np = None

    compute_fragment_levels_v2("CCOC(=O)c1ccccc1O")
    tol_v1 = float(getattr(cfg, "frag_mz_tol_da", 0.012))
    inv_2sig2_v1 = 1.0 / max(2.0 * ((0.55 * tol_v1) ** 2), 1e-8)
    tol_v2 = float(getattr(cfg, "frag_v2_tol_da", 0.005))
    w1_v2 = float(getattr(cfg, "frag_v2_w1", 1.0))
    w2_v2 = float(getattr(cfg, "frag_v2_w2", 0.6))
    tw = cfg.tri_policy_weights

    mol_to_rows: Dict[Any, List[int]] = {}
    for r, m in zip(rows, row_mols):
        mol_to_rows.setdefault(m, []).append(int(r))

    n_synth_total = 0
    n_tf_rescored = 0

    with torch.no_grad():
        for m, pool in pools.items():
            if not pool:
                continue
            nm = float(neutral_by_mol.get(m, 0.0) or 0.0)
            if nm <= 0.0:
                continue
            m_rows = mol_to_rows.get(m, [])
            if not m_rows:
                continue

            direct_items = [(ik, e) for ik, e in pool.items() if not e.get("is_repaired", False)]
            if not direct_items:
                continue
            for _, e in direct_items:
                e["is_repaired"] = False
                e["repair_support_votes"] = 0.0
                e["regio_support_votes"] = 0.0
                e["n_repair_parents"] = 0
                e["n_regio_parents"] = 0

            vmax_direct = max(float(e["votes"]) for _, e in direct_items)
            tf_pmax_direct = max((float(e.get("tf_prob_mean", 0.0)) for _, e in direct_items), default=1e-6)
            tf_pmax_direct = max(tf_pmax_direct, 1e-6)

            def _parent_strength(e):
                v_rel = float(e["votes"]) / vmax_direct
                tf_rel = float(e.get("tf_prob_mean", 0.0)) / tf_pmax_direct
                return 0.50 * v_rel + 0.50 * tf_rel

            sorted_direct = sorted(direct_items, key=lambda kv: (-_parent_strength(kv[1]), -float(kv[1].get("best_lp", -20.0))))
            new_cands: Dict[str, dict] = {}

            def _register_synth(smi_new: str, parent_e: dict, source_type: str, hop_discount: float = 1.0):
                info = parse_candidate(smi_new)
                if info is None:
                    return None
                can_smi, ik_new, mw_new = info
                if abs(mw_new - nm) > 0.005:
                    return None
                p_votes = float(parent_e["votes"]) * hop_discount
                p_lp = float(parent_e.get("best_lp", -2.0))
                if ik_new in pool:
                    if source_type == "regio":
                        pool[ik_new]["regio_support_votes"] = float(pool[ik_new].get("regio_support_votes", 0.0)) + p_votes
                        pool[ik_new]["n_regio_parents"] = int(pool[ik_new].get("n_regio_parents", 0)) + 1
                    else:
                        pool[ik_new]["repair_support_votes"] = float(pool[ik_new].get("repair_support_votes", 0.0)) + p_votes
                        pool[ik_new]["n_repair_parents"] = int(pool[ik_new].get("n_repair_parents", 0)) + 1
                    return can_smi

                if ik_new not in new_cands:
                    new_cands[ik_new] = {
                        "smiles": can_smi,
                        "mass": mw_new,
                        "votes": max(0.05, 0.25 * p_votes),
                        "lp": p_lp * max(0.05, 0.25 * p_votes),
                        "best_lp": p_lp,
                        "lps": [p_lp],
                        "pol_agree_score": 0.0,
                        "unc_gate": float(parent_e.get("unc_gate", 0.75)),
                        "is_repaired": True,
                        "source_type": source_type,
                        "repair_support_votes": p_votes if source_type != "regio" else 0.0,
                        "regio_support_votes": p_votes if source_type == "regio" else 0.0,
                        "n_repair_parents": 1 if source_type != "regio" else 0,
                        "n_regio_parents": 1 if source_type == "regio" else 0,
                        "parent_strength": _parent_strength(parent_e) * hop_discount,
                    }
                else:
                    nc = new_cands[ik_new]
                    nc["votes"] += 0.15 * p_votes
                    nc["lp"] += p_lp * 0.15 * p_votes
                    nc["lps"].append(p_lp)
                    if p_lp > nc["best_lp"]:
                        nc["best_lp"] = p_lp
                    if source_type == "regio":
                        nc["regio_support_votes"] += p_votes
                        nc["n_regio_parents"] += 1
                    else:
                        nc["repair_support_votes"] += p_votes
                        nc["n_repair_parents"] += 1
                    nc["parent_strength"] = max(nc["parent_strength"], _parent_strength(parent_e) * hop_discount)
                return can_smi

            # 1. Off-mass exact mass-delta repairs on top-45 candidates
            repaired_first_hop = []
            for ik, e in sorted_direct[:45]:
                dm = float(e["mass"]) - nm
                if abs(dm) <= 0.005:
                    continue
                m_obj = Chem.MolFromSmiles(e["smiles"])
                if m_obj is None:
                    continue
                for r_smi in repair_mass_delta_mol(m_obj, dm, nm):
                    c_smi = _register_synth(r_smi, e, "repair", hop_discount=1.0)
                    if c_smi is not None and len(repaired_first_hop) < 12:
                        repaired_first_hop.append((c_smi, e))

            # 2. On-mass ring regioisomer walk on top-12 on-mass direct candidates
            on_mass_direct = [(ik, e) for ik, e in sorted_direct if abs(float(e["mass"]) - nm) <= 0.005]
            for ik, e in on_mass_direct[:12]:
                m_obj = Chem.MolFromSmiles(e["smiles"])
                if m_obj is not None:
                    for w_smi in walk_ring_regioisomers(m_obj, nm):
                        _register_synth(w_smi, e, "regio", hop_discount=1.0)

            # 3. 2-hop repair -> regio walk on top-6 repaired candidates
            for r_smi, parent_e in repaired_first_hop[:6]:
                m_obj = Chem.MolFromSmiles(r_smi)
                if m_obj is not None:
                    for w_smi in walk_ring_regioisomers(m_obj, nm):
                        _register_synth(w_smi, parent_e, "repair2hop", hop_discount=0.65)

            if not new_cands:
                continue
            n_synth_total += len(new_cands)

            # Build spectral tensors & observed peak lists for molecule m
            spec_items = []
            s2s_base_items = []
            mzs_l, ints_l, raw_f_l = [], [], []
            obs_spectra_v1 = []
            obs_spectra_v2_all = []
            obs_spectra_v2_sub = []
            for r in m_rows:
                a_i = int(offsets[r])
                b_i = a_i + int(lengths[r])
                if b_i <= a_i:
                    continue
                rf = np.nan_to_num(np.array(features_mmap[r], dtype=np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
                if ce_override is not None:
                    ce_v = float(ce_override[r])
                    if math.isfinite(ce_v) and ce_v > 0.0:
                        rf[2] = ce_v
                if not math.isfinite(float(rf[2])) or float(rf[2]) <= 0.0:
                    rf[2] = 35.0
                f_sc = feature_scaler.transform(rf[cfg.feature_idx])
                m_a, i_a = clean_peaks(mzs_flat[a_i:b_i], ints_flat[a_i:b_i], max_peaks=cfg.max_peaks, rel_floor=cfg.min_peak_rel_int)
                if len(m_a) > 0:
                    spec_items.append((f_sc, m_a, i_a))
                    mzs_l.append(mzs_flat[a_i:b_i])
                    ints_l.append(ints_flat[a_i:b_i])
                    raw_f_l.append(rf)
                    # Base-peak [0, 1] normalized peaks matching MassSpecDataset.__getitem__
                    mz_bp = np.asarray(mzs_flat[a_i:b_i], dtype=np.float32).copy()
                    it_bp = np.asarray(ints_flat[a_i:b_i], dtype=np.float32).copy()
                    imx = float(it_bp.max()) if len(it_bp) > 0 else 0.0
                    if imx > 0.0:
                        it_bp = it_bp / imx
                    if cfg.min_peak_rel_int > 0.0 and len(mz_bp) > cfg.min_keep_peaks:
                        km = it_bp >= cfg.min_peak_rel_int
                        if int(km.sum()) >= cfg.min_keep_peaks:
                            mz_bp, it_bp = mz_bp[km], it_bp[km]
                        else:
                            ti = np.argpartition(-it_bp, cfg.min_keep_peaks)[:cfg.min_keep_peaks]
                            ti = ti[np.argsort(mz_bp[ti])]
                            mz_bp, it_bp = mz_bp[ti], it_bp[ti]
                    if cfg.max_peaks is not None and len(mz_bp) > cfg.max_peaks:
                        ti = np.argpartition(-it_bp, cfg.max_peaks)[:cfg.max_peaks]
                        ti = ti[np.argsort(mz_bp[ti])]
                        mz_bp, it_bp = mz_bp[ti], it_bp[ti]
                    s2s_base_items.append((f_sc, mz_bp, it_bp))

                prec = float(features_mmap[r, 1])
                ion_mode = float(features_mmap[r, 0])
                adduct_s = str(adduct_arr[r]) if adduct_arr is not None else "[M+H]+"
                qm, qp = clean_peaks(mzs_flat[a_i:b_i], ints_flat[a_i:b_i], max_peaks=80, rel_floor=0.005)
                frag_mask = (qm >= 30.0) & (qm < prec - 12.0)
                if int(frag_mask.sum()) >= 2:
                    fq_m = qm[frag_mask]
                    fq_w = np.sqrt(qp[frag_mask])
                    fq_w = fq_w / max(float(fq_w.sum()), 1e-8)
                    obs_spectra_v1.append((fq_m, fq_w, ion_mode, adduct_s, max(prec, 100.0)))
                raw_mz = np.asarray(mzs_flat[a_i:b_i], dtype=np.float64).ravel()
                raw_it = np.asarray(ints_flat[a_i:b_i], dtype=np.float64).ravel()
                ok = np.isfinite(raw_mz) & np.isfinite(raw_it) & (raw_it > 0.0)
                mz_v2, it_v2 = raw_mz[ok], raw_it[ok]
                if len(mz_v2) > 0:
                    carriers = _get_adduct_carriers(adduct_s, ion_mode)
                    shifts_v2 = np.array([car + dh * _FRAG_H for car in carriers for dh in _FRAG_H_SHIFTS], dtype=np.float64)
                    ns = len(shifts_v2)
                    tot_all = float(it_v2.sum())
                    if tot_all > 0.0:
                        iw_all = it_v2 / tot_all
                        q_all = (mz_v2[None, :] - shifts_v2[:, None]).ravel()
                        obs_spectra_v2_all.append((iw_all, q_all, ns, len(mz_v2)))
                    sub_mask = (mz_v2 >= 25.0) & (mz_v2 < prec - 3.5)
                    if int(sub_mask.sum()) >= 1:
                        mz_sub = mz_v2[sub_mask]
                        it_sub = it_v2[sub_mask]
                        tot_sub = float(it_sub.sum())
                        if tot_sub > 0.0:
                            iw_sub = it_sub / tot_sub
                            q_sub = (mz_sub[None, :] - shifts_v2[:, None]).ravel()
                            obs_spectra_v2_sub.append((iw_sub, q_sub, ns, len(mz_sub)))

            if not spec_items:
                continue

            has_merged_spec = False
            merged_spec_tuple = None
            if len(mzs_l) >= 2:
                m_mer, i_mer = merge_molecule_peaks(mzs_l, ints_l, merge_tol_da=0.005, max_peaks=cfg.max_peaks, min_rel_int=cfg.min_peak_rel_int)
                if len(m_mer) >= 4:
                    mean_rf = np.mean(np.stack(raw_f_l, axis=0), axis=0)
                    f_mer = feature_scaler.transform(mean_rf[cfg.feature_idx])
                    merged_spec_tuple = (f_mer, m_mer, i_mer)
                    has_merged_spec = True

            s2s_tf_items = list(spec_items)
            n_sin_rep = len(s2s_tf_items)
            sp_w_rep = np.full((n_sin_rep, 1), 1.0 / max(n_sin_rep, 1), dtype=np.float64)

            B_single = len(s2s_tf_items)
            F_d = len(s2s_tf_items[0][0])
            max_K_s = max(len(x[1]) for x in s2s_tf_items)
            feats_s = torch.zeros(B_single, F_d, dtype=torch.float32, device=device)
            mzs_s = torch.zeros(B_single, max_K_s, dtype=torch.float32, device=device)
            ints_s = torch.zeros(B_single, max_K_s, dtype=torch.float32, device=device)
            lens_s = torch.zeros(B_single, dtype=torch.long, device=device)
            for idx_s, (f_s, m_s, i_s) in enumerate(s2s_tf_items):
                k_l = len(m_s)
                feats_s[idx_s] = torch.from_numpy(np.asarray(f_s, dtype=np.float32)).to(device)
                mzs_s[idx_s, :k_l] = torch.from_numpy(np.asarray(m_s, dtype=np.float32)).to(device)
                ints_s[idx_s, :k_l] = torch.from_numpy(np.asarray(i_s, dtype=np.float32)).to(device)
                lens_s[idx_s] = k_l

            z_fp_info = None
            if fp_net is not None:
                fp_items = list(spec_items)
                has_merged = False
                if has_merged_spec and merged_spec_tuple is not None:
                    fp_items.append(merged_spec_tuple)
                    has_merged = True
                B_fp = len(fp_items)
                max_K_fp = max(len(x[1]) for x in fp_items)
                feats_fp = torch.zeros(B_fp, F_d, dtype=torch.float32, device=device)
                mzs_fp = torch.zeros(B_fp, max_K_fp, dtype=torch.float32, device=device)
                ints_fp = torch.zeros(B_fp, max_K_fp, dtype=torch.float32, device=device)
                lens_fp = torch.zeros(B_fp, dtype=torch.long, device=device)
                for idx_s, (f_s, m_s, i_s) in enumerate(fp_items):
                    k_l = len(m_s)
                    feats_fp[idx_s] = torch.from_numpy(np.asarray(f_s, dtype=np.float32)).to(device)
                    mzs_fp[idx_s, :k_l] = torch.from_numpy(np.asarray(m_s, dtype=np.float32)).to(device)
                    ints_fp[idx_s, :k_l] = torch.from_numpy(np.asarray(i_s, dtype=np.float32)).to(device)
                    lens_fp[idx_s] = k_l
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    logits_all = fp_net(feats_fp, mzs_fp, ints_fp, lens_fp).float().cpu().numpy()
                if has_merged and len(logits_all) >= 2:
                    z_mol = 0.60 * logits_all[:-1].mean(axis=0) + 0.40 * logits_all[-1]
                else:
                    z_mol = logits_all.mean(axis=0)
                z_cal = z_mol - log_pos_w_np
                p_cal = 1.0 / (1.0 + np.exp(-np.clip(z_cal, -20.0, 20.0)))
                pmi_vec = np.clip(z_cal - prior_logits_np, -6.0, 6.0)
                p_norm2 = float(np.sum(p_cal * p_cal))
                p_sum1 = float(np.sum(p_cal))
                z_fp_info = (pmi_vec, p_cal, p_norm2, p_sum1)

            # Score all new_cands with Frag Physics + SubstructureFPNet first
            for ik_n, nc in new_cands.items():
                s_v1 = 0.0
                sub_m = compute_neutral_subfragment_masses(nc["smiles"])
                if len(sub_m) > 0 and obs_spectra_v1:
                    spec_scores = []
                    cand_m = float(nc["mass"])
                    losses = cand_m - sub_m
                    losses = losses[(losses >= 14.0) & (losses <= 0.65 * cand_m)]
                    for fq_m, fq_w, ion_mode, adduct_s, prec_mz in obs_spectra_v1:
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
                        dm_f = np.minimum(np.abs(fq_m - theo[idx_r]), np.abs(fq_m - theo[idx_l]))
                        hit = np.where(dm_f <= tol_v1, np.exp(-dm_f * dm_f * inv_2sig2_v1), 0.0)
                        explained = float(np.sum(fq_w * hit))
                        expected_bg = min(0.30, len(theo) * (1.2 * tol_v1) / max(prec_mz, 150.0))
                        spec_scores.append(explained - expected_bg)
                    if spec_scores:
                        s_v1 = float(np.mean(spec_scores))
                nc["frag_score_v1"] = s_v1

                s_v2_all, s_v2_sub = 0.0, 0.0
                lv_info = compute_fragment_levels_v2(nc["smiles"])
                if lv_info is not None:
                    k0_arr, k1_arr, k2_arr, form_s = lv_info
                    nc["mol_formula"] = form_s
                    if obs_spectra_v2_all:
                        sc_all = []
                        for iw, q, ns, npk in obs_spectra_v2_all:
                            best = np.zeros(npk, dtype=np.float64)
                            for arr, wt in zip((k0_arr, k1_arr, k2_arr), (1.0, w1_v2, w2_v2)):
                                if len(arr) == 0 or wt <= 0.0:
                                    continue
                                a_idx = np.searchsorted(arr, q - tol_v2, "left")
                                b_idx = np.searchsorted(arr, q + tol_v2, "right")
                                hit = (b_idx > a_idx).reshape(ns, npk).any(axis=0)
                                best = np.where(hit & (wt > best), wt, best)
                            sc_all.append(float(iw @ best))
                        s_v2_all = float(np.mean(sc_all))
                    if obs_spectra_v2_sub:
                        sc_sub = []
                        for iw, q, ns, npk in obs_spectra_v2_sub:
                            best = np.zeros(npk, dtype=np.float64)
                            for arr, wt in zip((k1_arr, k2_arr), (w1_v2, w2_v2)):
                                if len(arr) == 0 or wt <= 0.0:
                                    continue
                                a_idx = np.searchsorted(arr, q - tol_v2, "left")
                                b_idx = np.searchsorted(arr, q + tol_v2, "right")
                                hit = (b_idx > a_idx).reshape(ns, npk).any(axis=0)
                                best = np.where(hit & (wt > best), wt, best)
                            sc_sub.append(float(iw @ best))
                        s_v2_sub = float(np.mean(sc_sub))
                else:
                    nc["mol_formula"] = f"m_{round(float(nc['mass']), 3)}"
                nc["frag_v2_all"] = s_v2_all
                nc["frag_v2_sub"] = s_v2_sub

                if z_fp_info is not None:
                    pmi_vec, p_cal, p_norm2, p_sum1 = z_fp_info
                    packed_c = compute_packed_fp_6311(nc["smiles"])
                    bits_c = np.unpackbits(packed_c)[:_FP6311_DIM][active_idx_np].astype(np.float32)
                    n_on = float(bits_c.sum())
                    if n_on > 0.0:
                        dot_z = float(np.dot(bits_c, pmi_vec)) / math.sqrt(n_on + 4.0)
                        dot_p = float(np.dot(bits_c, p_cal))
                        cos_p = dot_p / math.sqrt(max(n_on * p_norm2, 1e-6))
                        tan_p = dot_p / max(n_on + p_sum1 - dot_p, 1e-6)
                    else:
                        dot_z, cos_p, tan_p = 0.0, 0.0, 0.0
                    nc["fp_dot_norm"] = dot_z
                    nc["fp_cos_prob"] = cos_p
                    nc["fp_tan_prob"] = tan_p
                    nc["fp_comb_raw"] = 0.45 * cos_p + 0.35 * tan_p + 0.20 * math.tanh(0.5 * (dot_z / 0.35))
                else:
                    nc["fp_dot_norm"] = 0.0
                    nc["fp_cos_prob"] = 0.0
                    nc["fp_tan_prob"] = 0.0
                    nc["fp_comb_raw"] = 0.0

            # Prune new_cands to top 36 per molecule and run Tri-Policy Teacher-Forced Rescoring + Unconditional LM Prior
            ranked_new = sorted(
                new_cands.items(),
                key=lambda kv: -(
                    0.45 * kv[1]["parent_strength"]
                    + 0.40 * kv[1]["frag_v2_sub"]
                    + 0.45 * kv[1]["fp_comb_raw"]
                    + 0.10 * math.log1p(kv[1]["repair_support_votes"] + kv[1]["regio_support_votes"])
                ),
            )[:36]

            if ranked_new:
                valid_new = []
                dec_rows, tgt_rows, tok_lens = [], [], []
                for ik_n, nc in ranked_new:
                    toks = smiles_tokenizer.tokenize(nc["smiles"])
                    if not toks or len(toks) > cfg.max_smiles_len - 1:
                        continue
                    tids = [smiles_tokenizer.token_to_id.get(t, smiles_tokenizer.unk_idx) for t in toks]
                    valid_new.append((ik_n, nc))
                    dec_rows.append([smiles_tokenizer.bos_idx] + tids)
                    tgt_rows.append(tids + [smiles_tokenizer.eos_idx])
                    tok_lens.append(len(tids) + 1)
                if valid_new:
                    K_n = len(valid_new)
                    max_L = max(len(r) for r in dec_rows)
                    dec_t = torch.full((K_n, max_L), smiles_tokenizer.pad_idx, dtype=torch.long, device=device)
                    tgt_t = torch.full((K_n, max_L), smiles_tokenizer.pad_idx, dtype=torch.long, device=device)
                    for k_i, (dr, tr) in enumerate(zip(dec_rows, tgt_rows)):
                        dec_t[k_i, :len(dr)] = torch.tensor(dr, dtype=torch.long, device=device)
                        tgt_t[k_i, :len(tr)] = torch.tensor(tr, dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                        all_seq_lps = gen_model.score_candidates_all_policies(feats_s, mzs_s, ints_s, lens_s, dec_t, tgt_t)
                        lm_logits = gen_model.smiles_decoder(dec_t, mem=None)
                    lm_log_p = torch.log_softmax(lm_logits.float(), dim=-1)
                    lm_tok_lp = lm_log_p.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1).cpu().numpy()

                    for p_i, seq_lp_p in enumerate(all_seq_lps):
                        seq_lp_np = seq_lp_p.float().cpu().numpy()
                        probs_np = np.exp(np.clip(seq_lp_np, -30.0, 0.0))
                        mean_probs = (probs_np * sp_w_rep).sum(axis=0)
                        lme_lps = np.log(np.clip(mean_probs, 1e-13, 1.0))
                        mean_lps = 0.70 * lme_lps + 0.30 * (np.clip(seq_lp_np, -18.0, 0.0) * sp_w_rep).sum(axis=0)
                        max_lps = seq_lp_np.max(axis=0)
                        for k_i, (ik_n, nc) in enumerate(valid_new):
                            nc.setdefault("pol_tf_prob", {})[p_i] = float(mean_probs[k_i])
                            nc.setdefault("pol_tf_mean_lp", {})[p_i] = float(mean_lps[k_i])
                            nc.setdefault("pol_tf_max_lp", {})[p_i] = float(max_lps[k_i])

                    for k_i, (ik_n, nc) in enumerate(valid_new):
                        ptf = nc["pol_tf_prob"]
                        ptf_mlp = nc["pol_tf_mean_lp"]
                        ptf_xlp = nc["pol_tf_max_lp"]
                        tf_p = sum(float(tw[p]) * ptf[p] for p in range(len(tw)) if p in ptf)
                        tf_mlp = sum(float(tw[p]) * ptf_mlp[p] for p in range(len(tw)) if p in ptf_mlp)
                        tf_xlp = sum(float(tw[p]) * ptf_xlp[p] for p in range(len(tw)) if p in ptf_xlp)
                        nc["tf_prob_mean"] = float(tf_p)
                        nc["tf_geom_prob"] = float(math.exp(max(min(tf_mlp, 0.0), -30.0)))
                        nc["tf_mean_lp"] = float(tf_mlp)
                        nc["tf_max_lp"] = float(tf_xlp)
                        nc["best_lp"] = max(float(nc["best_lp"]), float(tf_xlp))
                        L_k = tok_lens[k_i]
                        vlp = lm_tok_lp[k_i, :L_k]
                        nc["lm_raw_mean"] = float(vlp.mean()) if L_k > 0 else -2.0
                        nc["lm_raw_min"] = max(float(vlp.min()), -8.0) / 8.0 if L_k > 0 else -1.0
                        n_tf_rescored += 1

            # Normalize relative Frag, FP, and MBR scores against direct on-mass reference pool
            direct_form_frag: Dict[str, List[Tuple[float, float]]] = {}
            direct_form_fp: Dict[str, List[float]] = {}
            direct_fp_combs = [float(e.get("fp_comb_raw", 0.0)) for _, e in on_mass_direct]
            for _, e_d in on_mass_direct:
                fs = str(e_d.get("mol_formula") or f"m_{round(float(e_d['mass']), 3)}")
                direct_form_frag.setdefault(fs, []).append((float(e_d.get("frag_v2_all", 0.0)), float(e_d.get("frag_v2_sub", 0.0))))
                direct_form_fp.setdefault(fs, []).append(float(e_d.get("fp_comb_raw", 0.0)))

            direct_fps_scafs = []
            w_sum_d = 0.0
            for _, e_d in on_mass_direct:
                fp_d, sc_d = _get_fp_and_scaf(e_d["smiles"])
                if fp_d is not None:
                    wd = max(1e-4, _parent_strength(e_d))
                    direct_fps_scafs.append((fp_d, sc_d, wd))
                    w_sum_d += wd
            mbr_tan_max_d = max((float(e_d.get("mbr_tan_rel", 1.0)) for _, e_d in on_mass_direct), default=1.0)

            for ik_n, nc in ranked_new:
                fs = str(nc.get("mol_formula") or f"m_{round(float(nc['mass']), 3)}")
                ug = float(nc.get("unc_gate", 0.75))
                ref_fr = direct_form_frag.get(fs, [])
                if ref_fr:
                    all_a = [x[0] for x in ref_fr] + [nc["frag_v2_all"]]
                    all_s = [x[1] for x in ref_fr] + [nc["frag_v2_sub"]]
                    sub_gap = nc["frag_v2_sub"] - max(all_s)
                    iso_z = float(np.clip((nc["frag_v2_all"] - float(np.mean(all_a))) / max(float(np.std(all_a)), 0.03), -2.5, 2.5))
                else:
                    sub_gap, iso_z = 0.0, 0.0
                nc["frag_v2_sub_gap"] = sub_gap
                nc["frag_v2_iso_z"] = iso_z
                nc["frag_score"] = 0.22 * nc["frag_score_v1"] + ug * (0.28 * sub_gap + 0.28 * iso_z)

                ref_fp = direct_form_fp.get(fs, []) or direct_fp_combs
                if ref_fp:
                    all_fc = list(ref_fp) + [nc["fp_comb_raw"]]
                    fp_gap = nc["fp_comb_raw"] - max(all_fc)
                    fp_z = float(np.clip((nc["fp_comb_raw"] - float(np.mean(all_fc))) / max(float(np.std(all_fc)), 0.015), -2.5, 2.5))
                else:
                    fp_gap, fp_z = 0.0, 0.0
                nc["fp_iso_gap"] = fp_gap
                nc["fp_iso_z"] = fp_z
                nc["fp_score"] = ug * (0.50 * fp_gap + 0.50 * fp_z)

                fp_n, sc_n = _get_fp_and_scaf(nc["smiles"])
                if fp_n is not None and direct_fps_scafs and w_sum_d > 0.0:
                    t_acc = sum(wd * DataStructs.TanimotoSimilarity(fp_n, fp_d) for fp_d, _, wd in direct_fps_scafs) / w_sum_d
                    s_acc = sum(wd for _, sc_d, wd in direct_fps_scafs if sc_n and sc_n == sc_d) / w_sum_d
                    nc["mbr_tan_rel"] = min(1.0, t_acc / max(mbr_tan_max_d, 0.35))
                    nc["mbr_scaf"] = s_acc
                else:
                    nc["mbr_tan_rel"] = 0.5
                    nc["mbr_scaf"] = 0.0
                lm_rm = float(nc.get("lm_raw_mean", -0.5))
                lm_rn = float(nc.get("lm_raw_min", -0.3))
                nc["lm_mean_rel"] = float(np.clip(lm_rm + 0.35, -3.0, 0.0))
                nc["lm_min_rel"] = float(np.clip(lm_rn + 0.15, -3.0, 0.0))

                pool[ik_n] = nc

    return n_synth_total, n_tf_rescored



_RLVR_PROP_CACHE: Dict[str, Optional[Tuple[str, str, float, str, Any, str]]] = {}


def _get_rlvr_chem_props(smi: str) -> Optional[Tuple[str, str, float, str, Any, str]]:
    if not smi:
        return None
    if smi in _RLVR_PROP_CACHE:
        return _RLVR_PROP_CACHE[smi]
    res = None
    try:
        mol = Chem.MolFromSmiles(smi, sanitize=True)
        if mol is not None:
            c_smi = Chem.MolToSmiles(mol, canonical=True)
            ik = Chem.MolToInchiKey(mol)
            ik14 = ik[:14] if ik else c_smi
            mw = float(ExactMolWt(mol))
            form = rdMolDescriptors.CalcMolFormula(mol)
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            try:
                core = MurckoScaffold.GetScaffoldForMol(mol)
                scaf = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core), canonical=True) if core.GetNumAtoms() > 0 else ""
            except Exception:
                scaf = ""
            res = (c_smi, ik14, mw, form, fp, scaf)
    except Exception:
        res = None
    if len(_RLVR_PROP_CACHE) < 250_000:
        _RLVR_PROP_CACHE[smi] = res
    return res


def _synthesize_insilico_ms2_item(
    smi: str,
    smiles_tokenizer: SmilesTokenizer,
    feature_scaler: RobustFeatureScaler,
    cfg: S2SConfig,
    rng: np.random.Generator,
) -> Optional[dict]:
    """Synthesizes a physically grounded in-silico MS/MS spectrum + 8D scaled feature vector from SMILES."""
    props = _get_rlvr_chem_props(smi)
    if props is None:
        return None
    c_smi, _, nm, _, _, _ = props
    if nm < 110.0 or nm > 1050.0:
        return None
    toks = smiles_tokenizer.tokenize(c_smi)[: cfg.max_smiles_len - 2]
    if len(toks) < 4:
        return None
    tids = [smiles_tokenizer.token_to_id.get(t, smiles_tokenizer.unk_idx) for t in toks]
    dec_in = [smiles_tokenizer.bos_idx] + tids
    tgt_ids = tids + [smiles_tokenizer.eos_idx]

    sub_m = compute_neutral_subfragment_masses(c_smi)
    if len(sub_m) < 2:
        return None

    # Sample ionization & adduct regime matching CASMI test distribution
    u_add = float(rng.random())
    if u_add < 0.72:
        ion_mode, adduct_cat, adduct_delta = 1.0, 1.0, 1.007276
    elif u_add < 0.82:
        ion_mode, adduct_cat, adduct_delta = 1.0, 2.0, 22.989221
    elif u_add < 0.90:
        ion_mode, adduct_cat, adduct_delta = 1.0, 3.0, -17.003289
    else:
        ion_mode, adduct_cat, adduct_delta = -1.0, 4.0, -1.007276

    prec_mz = nm + adduct_delta
    if prec_mz < 90.0 or prec_mz > 1180.0:
        return None
    ce_ev = float(rng.choice([20.0, 30.0, 40.0, 50.0, 60.0]) + rng.uniform(-3.0, 3.0))
    ce_norm = max(0.0, min(1.0, (ce_ev - 15.0) / 50.0))

    raw_mzs: List[float] = []
    raw_ints: List[float] = []

    # 1. Surviving precursor ion & core [M+H]+ ion
    prec_surv_int = float(math.exp(-1.8 * ce_norm) * rng.uniform(0.25, 1.0))
    raw_mzs.append(prec_mz + float(rng.normal(0.0, 0.0008)))
    raw_ints.append(prec_surv_int)
    if adduct_cat in (2.0, 3.0):
        core_mz = nm + 1.007276
        raw_mzs.append(core_mz + float(rng.normal(0.0, 0.0010)))
        raw_ints.append(float(0.45 * math.exp(-1.2 * ce_norm) * rng.uniform(0.3, 1.0)))

    # 2. Neutral-loss ions from precursor (H2O, CO, CO2, NH3, CH3OH)
    for nl_da, nl_w in ((18.010565, 0.55), (27.994915, 0.40), (43.989829, 0.35), (17.026549, 0.30)):
        if prec_mz - nl_da >= 50.0 and rng.random() < 0.65:
            raw_mzs.append(prec_mz - nl_da + float(rng.normal(0.0, 0.0012)))
            raw_ints.append(float(nl_w * (1.1 - 0.5 * ce_norm) * rng.lognormal(0.0, 0.35)))

    # 3. Bond-cleavage & retro-Diels-Alder charged subfragments
    shifts = [1.007276, -1.008374, 2.015101] if ion_mode > 0 else [-1.007276, -2.015101]
    n_pick = min(len(sub_m), int(rng.integers(10, 42)))
    picked_sub = rng.choice(sub_m, size=n_pick, replace=False)
    for sm in picked_sub:
        sh = float(rng.choice(shifts, p=[0.65, 0.20, 0.15] if ion_mode > 0 else [0.75, 0.25]))
        fmz = float(sm) + sh + float(rng.normal(0.0, 0.0012))
        if 35.0 <= fmz <= prec_mz - 10.0:
            rel_pos = fmz / max(prec_mz, 100.0)
            ce_pref = (1.0 - rel_pos) * ce_norm + rel_pos * (1.0 - ce_norm)
            f_int = float(max(0.01, (0.20 + 0.80 * ce_pref) * rng.lognormal(-0.4, 0.65)))
            raw_mzs.append(fmz)
            raw_ints.append(f_int)
            # 13C isotope satellite peak (+1.00335 Da) for intense fragments
            if f_int > 0.25 and rng.random() < 0.60:
                n_c_approx = max(1.0, float(sm) / 14.0)
                iso_ratio = min(0.45, 0.011 * n_c_approx)
                raw_mzs.append(fmz + 1.003355 + float(rng.normal(0.0, 0.0010)))
                raw_ints.append(f_int * iso_ratio)

    if len(raw_mzs) < 4:
        return None
    mzs_arr = np.asarray(raw_mzs, dtype=np.float32)
    ints_arr = np.asarray(raw_ints, dtype=np.float32)
    if len(mzs_arr) > cfg.max_peaks:
        top_k = np.argpartition(-ints_arr, cfg.max_peaks)[: cfg.max_peaks]
        mzs_arr, ints_arr = mzs_arr[top_k], ints_arr[top_k]
    order = np.argsort(mzs_arr)
    mzs_arr = mzs_arr[order]
    ints_arr = ints_arr[order] / max(float(ints_arr.max()), 1e-6)

    raw_feat = np.array(
        [ion_mode, prec_mz, ce_ev, 1.0, 1.0, adduct_cat, adduct_delta, nm],
        dtype=np.float32,
    )
    scaled_feat = feature_scaler.transform(raw_feat[cfg.feature_idx])
    return {
        "features": torch.from_numpy(scaled_feat),
        "mzs": torch.from_numpy(mzs_arr),
        "intensities": torch.from_numpy(ints_arr),
        "length": len(mzs_arr),
        "dec_in": dec_in,
        "tgt": tgt_ids,
        "smiles": c_smi,
    }


def train_stage3_synth_ms2(
    raw_model: SpectralSmilesTransformer,
    lm_ckpt: Optional[dict],
    train_dataset: MassSpecDataset,
    train_idx: np.ndarray,
    lib_arr: np.ndarray,
    key_arr: np.ndarray,
    smiles_arr: np.ndarray,
    held_out_keys: frozenset,
    smiles_tokenizer: SmilesTokenizer,
    feature_scaler: RobustFeatureScaler,
    cfg: S2SConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
    name: str,
) -> Tuple[Dict[str, torch.Tensor], List[dict]]:
    """Carbon-X Stage 3: Synthetic In-Silico MS/MS Pre-Training on Novel Pretrained-LM Natural Products + Rare Scaffolds."""
    t_s3 = time.time()
    rng = np.random.default_rng(cfg.seed + 303)

    # 1. Sample novel natural-product structures unconditionally from pretrained SMILES LM (smiles_lm.pt)
    synth_smiles_pool: List[str] = []
    seen_synth_iks = set(held_out_keys)
    if lm_ckpt is not None and "state_dict" in lm_ckpt:
        uncond_cfg = copy.deepcopy(raw_model.dec_cfg)
        uncond_cfg.cross_attention = False
        uncond_lm = SmilesDecoder(uncond_cfg).to(device).eval()
        uncond_lm.load_state_dict(lm_ckpt["state_dict"], strict=False)
        with torch.no_grad():
            for _ in range(6):
                B_gen = 256
                gen = torch.full((B_gen, 1), smiles_tokenizer.bos_idx, dtype=torch.long, device=device)
                fin = torch.zeros(B_gen, dtype=torch.bool, device=device)
                kv_c = [[None, None] for _ in range(len(uncond_lm.blocks))]
                for step in range(cfg.rlvr_max_gen_len):
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                        logits = uncond_lm.forward_step(gen[:, -1:], step, kv_c, mem_pad=None, mem_kvs=None)
                    probs = torch.softmax(logits.float() / 0.85, dim=-1)
                    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)
                    nxt = torch.multinomial(probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12), 1)
                    nxt = torch.where(fin.unsqueeze(1), torch.full_like(nxt, smiles_tokenizer.pad_idx), nxt)
                    gen = torch.cat([gen, nxt], dim=1)
                    fin = fin | (nxt.squeeze(1) == smiles_tokenizer.eos_idx)
                    if fin.all():
                        break
                for seq in gen[:, 1:].cpu().tolist():
                    smi = smiles_tokenizer.decode(seq)
                    pr = _get_rlvr_chem_props(smi)
                    if pr is not None:
                        c_s, ik14, mw, form, _, scaf = pr
                        if (
                            ik14 not in seen_synth_iks
                            and 150.0 <= mw <= 900.0
                            and scaf != ""
                            and ("O" in form or "N" in form)
                        ):
                            seen_synth_iks.add(ik14)
                            synth_smiles_pool.append(c_s)
        del uncond_lm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    n_lm_novel = len(synth_smiles_pool)
    # 2. Augment with rare non-enveda180 natural product scaffolds from train_idx
    np_train_rows = train_idx[lib_arr[train_idx] != "enveda-180"]
    rng.shuffle(np_train_rows)
    seen_np_iks = set()
    for r in np_train_rows:
        ik = str(key_arr[r])
        if ik in seen_np_iks or ik in held_out_keys:
            continue
        smi = str(smiles_arr[r])
        if len(smi) <= cfg.rlvr_max_gen_len - 2:
            seen_np_iks.add(ik)
            synth_smiles_pool.append(smi)
            if len(synth_smiles_pool) >= n_lm_novel + 2500:
                break

    log(f"[{name}][Stage3-SynthMS2] built synthetic SMILES pool: {len(synth_smiles_pool):,} molecules "
        f"(novel_from_pretrained_LM={n_lm_novel:,}, rare_train_NP={len(synth_smiles_pool) - n_lm_novel:,})")

    # 3. Freeze spectral encoder + lower 5 decoder blocks (identical to exp8_mass_gated_rlvr)
    ref_decoder = copy.deepcopy(raw_model.smiles_decoder).to(device).eval()
    for p in ref_decoder.parameters():
        p.requires_grad_(False)
    ref_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}

    n_dec_blocks = len(raw_model.smiles_decoder.blocks)
    half_blk = n_dec_blocks // 2
    fast_params, slow_params = [], []
    for n, p in raw_model.named_parameters():
        if not n.startswith("smiles_decoder."):
            p.requires_grad_(False)
            continue
        if ".xattn." in n or ".ln_x." in n or n.endswith(".x_gate") or ".ln_f." in n or ".head." in n:
            p.requires_grad_(True)
            fast_params.append(p)
        elif n.startswith("smiles_decoder.blocks."):
            b_idx = int(n.split(".")[2])
            if b_idx >= half_blk:
                p.requires_grad_(True)
                slow_params.append(p)
            else:
                p.requires_grad_(False)
        else:
            p.requires_grad_(False)

    s3_opt = torch.optim.AdamW(
        [
            {"params": fast_params, "lr": cfg.synth_lr, "weight_decay": 1e-3},
            {"params": slow_params, "lr": cfg.synth_lr * 0.25, "weight_decay": 1e-3},
        ],
        betas=(0.9, 0.95),
    )
    ema_state = {k: v.detach().cpu().clone().float() if v.is_floating_point() else v.detach().cpu().clone()
                 for k, v in raw_model.state_dict().items()}
    sft_ce = nn.CrossEntropyLoss(ignore_index=smiles_tokenizer.pad_idx)
    s3_history: List[dict] = []
    bs = int(cfg.synth_batch_size)
    n_synth_half = bs // 2
    n_real_half = bs - n_synth_half
    acc_ce = acc_kl = 0.0
    acc_steps = 0

    for step in range(1, cfg.synth_sft_steps + 1):
        batch_items = []
        attempts = 0
        while len(batch_items) < n_synth_half and attempts < n_synth_half * 3:
            attempts += 1
            smi_c = synth_smiles_pool[int(rng.integers(0, len(synth_smiles_pool)))]
            item = _synthesize_insilico_ms2_item(smi_c, smiles_tokenizer, feature_scaler, cfg, rng)
            if item is not None:
                batch_items.append(item)
        real_pick = rng.choice(np_train_rows, size=n_real_half, replace=False)
        for r_idx in real_pick:
            # Map global row index into train_dataset local index
            pass
        # Build real items directly via MassSpecDataset helper
        real_ds = MassSpecDataset(
            indices=real_pick,
            features=train_dataset.features,
            offsets=train_dataset.offsets,
            lengths=train_dataset.lengths,
            mzs=train_dataset.mzs,
            ints=train_dataset.ints,
            smiles_arr=train_dataset.smiles_arr,
            max_peaks=cfg.max_peaks,
            min_peak_rel_int=cfg.min_peak_rel_int,
            min_keep_peaks=cfg.min_keep_peaks,
            feature_idx=cfg.feature_idx,
            scaler=feature_scaler,
            smi_variants=train_dataset.smi_variants,
            bos_idx=smiles_tokenizer.bos_idx,
            eos_idx=smiles_tokenizer.eos_idx,
            ce_override=train_dataset.ce_override,
        )
        for i_r in range(len(real_ds)):
            batch_items.append(real_ds[i_r])

        b = collate_spectral_batch(batch_items, pad_idx=smiles_tokenizer.pad_idx)
        feats = b["features"].to(device, non_blocking=True)
        mzs = b["mzs"].to(device, non_blocking=True)
        ints = b["intensities"].to(device, non_blocking=True)
        lens = b["lengths"].to(device, non_blocking=True)
        dec_in = b["decoder_input_ids"].to(device, non_blocking=True)
        tgts = b["target_ids"].to(device, non_blocking=True)

        raw_model.train()
        s3_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            with torch.no_grad():
                mem, mem_pad = raw_model.encode(feats, mzs, ints, lens)
                ref_logits = ref_decoder(dec_in, mem=mem, mem_pad=mem_pad)
                ref_lp = torch.log_softmax(ref_logits.float(), dim=-1)
            cur_logits = raw_model.smiles_decoder(dec_in, mem=mem, mem_pad=mem_pad)
            cur_lp = torch.log_softmax(cur_logits.float(), dim=-1)
            ce_loss = sft_ce(cur_logits.float().reshape(-1, cur_logits.shape[-1]), tgts.reshape(-1))
            valid_m = (tgts != smiles_tokenizer.pad_idx).float()
            cur_p = torch.exp(cur_lp)
            tok_kl = (cur_p * (cur_lp - ref_lp)).sum(dim=-1)
            kl_loss = (tok_kl * valid_m).sum() / valid_m.sum().clamp(min=1.0)
            loss = ce_loss + 0.15 * kl_loss

        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fast_params + slow_params, max_norm=0.5)
            s3_opt.step()
            with torch.no_grad():
                for b_blk in raw_model.smiles_decoder.blocks:
                    b_blk.x_gate.clamp_(min=-2.0, max=2.0)
                for e_blk in raw_model.encoder_layers:
                    if hasattr(e_blk, "edge_val_gate"):
                        e_blk.edge_val_gate.clamp_(min=-2.0, max=2.0)
                d_ema = 0.985
                for k, v in raw_model.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].mul_(d_ema).add_(v.detach().cpu().float(), alpha=(1.0 - d_ema))
            acc_ce += float(ce_loss.item())
            acc_kl += float(kl_loss.item())
            acc_steps += 1

        if step % 30 == 0 or step == cfg.synth_sft_steps:
            d = max(1, acc_steps)
            rec = {
                "stage3_step": step,
                "ce_loss": round(acc_ce / d, 4),
                "kl_nats": round(acc_kl / d, 5),
                "elapsed_s": round(time.time() - t_s3, 1),
            }
            s3_history.append(rec)
            log(f"[{name}][Stage3 {step:3d}/{cfg.synth_sft_steps}] CE={rec['ce_loss']:.4f} | KL={rec['kl_nats']:.5f} | {rec['elapsed_s']:.1f}s")
            acc_ce = acc_kl = 0.0
            acc_steps = 0

    with torch.no_grad():
        for k, p_ref in ref_state.items():
            if k in ema_state and ema_state[k].is_floating_point():
                ema_state[k].mul_(0.75).add_(p_ref.float(), alpha=0.25)
    del ref_decoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for p in raw_model.parameters():
        p.requires_grad_(True)
    raw_model.load_state_dict(ema_state)
    raw_model.eval()
    log(f"[{name}][Stage3-SynthMS2] finished {cfg.synth_sft_steps} synthetic+real domain-bridging steps in {time.time() - t_s3:.1f}s!")
    return ema_state, s3_history


def train_merged_spec_encoder_unfreeze(
    raw_model: SpectralSmilesTransformer,
    train_dataset: MassSpecDataset,
    train_idx: np.ndarray,
    lib_arr: np.ndarray,
    key_arr: np.ndarray,
    smiles_arr: np.ndarray,
    smiles_tokenizer: SmilesTokenizer,
    feature_scaler: RobustFeatureScaler,
    cfg: S2SConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
    name: str,
) -> Tuple[Dict[str, torch.Tensor], List[dict]]:
    """Todo 4 (exp15): Exact Monoisotopic Mass Conditioning + Multi-Spectrum Merged SFT with Unfrozen Top PairwiseEncoder Layers."""
    t_u0 = time.time()
    rng = np.random.default_rng(cfg.seed + 515)

    # 1. Group training rows by molecule and compute exact monoisotopic mass + merged multi-energy spectra
    mol_to_rows: Dict[str, List[int]] = {}
    for r in train_idx:
        mol_to_rows.setdefault(str(key_arr[r]), []).append(int(r))

    non_e180_mols = [k for k, rl in mol_to_rows.items() if str(lib_arr[rl[0]]) != "enveda-180"]
    e180_mols = [k for k, rl in mol_to_rows.items() if str(lib_arr[rl[0]]) == "enveda-180"]
    if len(e180_mols) > 25000:
        e180_mols = [e180_mols[i] for i in np.sort(rng.choice(len(e180_mols), 25000, replace=False))]
    selected_mols = non_e180_mols + e180_mols

    merged_np_items: List[dict] = []
    merged_e180_items: List[dict] = []
    single_np_items: List[dict] = []
    single_e180_items: List[dict] = []
    n_exact_mass_snapped = 0

    for ik14 in selected_mols:
        r_list = mol_to_rows[ik14][:4]
        smi = str(smiles_arr[r_list[0]])
        pr = _get_rlvr_chem_props(smi)
        if pr is None:
            continue
        c_smi, _, gt_mw, _, _, _ = pr
        vars_list = train_dataset.smi_variants.get(smi) if train_dataset.smi_variants is not None else None
        if vars_list:
            tids = vars_list[0]
        else:
            toks = smiles_tokenizer.tokenize(c_smi)[: cfg.max_smiles_len - 2]
            if len(toks) < 2:
                continue
            tids = [smiles_tokenizer.token_to_id.get(t, smiles_tokenizer.unk_idx) for t in toks]
        dec_in = [smiles_tokenizer.bos_idx] + tids
        tgt_ids = tids + [smiles_tokenizer.eos_idx]
        is_np = str(lib_arr[r_list[0]]) != "enveda-180"

        by_prec_grp: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for r_i, r in enumerate(r_list):
            a_i = int(train_dataset.offsets[r])
            k_i = int(train_dataset.lengths[r])
            if k_i <= 0:
                continue
            rf = np.nan_to_num(np.asarray(train_dataset.features[r], dtype=np.float32).copy(), nan=0.0, posinf=0.0, neginf=0.0)
            if train_dataset.ce_override is not None:
                ce_v = float(train_dataset.ce_override[r])
                if math.isfinite(ce_v) and ce_v > 0.0:
                    rf[2] = ce_v
            if not math.isfinite(float(rf[2])) or float(rf[2]) <= 0.0:
                rf[2] = 35.0
            # Exact monoisotopic neutral mass & precursor mass conditioning fix
            if abs(float(rf[7]) - gt_mw) <= 1.5:
                if abs(float(rf[7]) - gt_mw) > 0.002:
                    n_exact_mass_snapped += 1
                mult = max(float(rf[3]), 1.0)
                z_mag = max(float(rf[5]), 1.0)
                delta = float(rf[6])
                rf[7] = float(gt_mw)
                rf[1] = float((mult * gt_mw + delta) / z_mag)

            mz_sl = train_dataset.mzs[a_i : a_i + k_i]
            int_sl = train_dataset.ints[a_i : a_i + k_i]
            pkey = (int(round(float(rf[0]))), int(round(float(rf[1]) * 5.0)))
            by_prec_grp.setdefault(pkey, []).append((rf, mz_sl, int_sl))

            if r_i < 2:
                mz_c = mz_sl.copy()
                it_c = int_sl.copy()
                imx = float(it_c.max()) if len(it_c) > 0 else 0.0
                if imx > 0.0:
                    it_c = it_c / imx
                if cfg.min_peak_rel_int > 0.0 and len(mz_c) > cfg.min_keep_peaks:
                    km = it_c >= cfg.min_peak_rel_int
                    if int(km.sum()) >= cfg.min_keep_peaks:
                        mz_c, it_c = mz_c[km], it_c[km]
                    else:
                        ti = np.argpartition(-it_c, cfg.min_keep_peaks)[: cfg.min_keep_peaks]
                        ti = ti[np.argsort(mz_c[ti])]
                        mz_c, it_c = mz_c[ti], it_c[ti]
                if cfg.max_peaks is not None and len(mz_c) > cfg.max_peaks:
                    ti = np.argpartition(-it_c, cfg.max_peaks)[: cfg.max_peaks]
                    ti = ti[np.argsort(mz_c[ti])]
                    mz_c, it_c = mz_c[ti], it_c[ti]
                f_sc = feature_scaler.transform(rf[cfg.feature_idx])
                s_item = {
                    "features": torch.from_numpy(f_sc),
                    "mzs": torch.from_numpy(mz_c),
                    "intensities": torch.from_numpy(it_c),
                    "length": len(mz_c),
                    "dec_in": dec_in,
                    "tgt": tgt_ids,
                    "smiles": c_smi,
                }
                if is_np:
                    single_np_items.append(s_item)
                else:
                    single_e180_items.append(s_item)

        for _, grp in by_prec_grp.items():
            if len(grp) < 2:
                continue
            m_mer, i_mer = merge_molecule_peaks(
                [g[1] for g in grp],
                [g[2] for g in grp],
                merge_tol_da=0.005,
                max_peaks=cfg.max_peaks,
                min_rel_int=cfg.min_peak_rel_int,
            )
            if len(m_mer) >= 4:
                mean_rf = np.mean(np.stack([g[0] for g in grp], axis=0), axis=0)
                f_mer = feature_scaler.transform(mean_rf[cfg.feature_idx])
                m_item = {
                    "features": torch.from_numpy(f_mer),
                    "mzs": torch.from_numpy(m_mer),
                    "intensities": torch.from_numpy(i_mer),
                    "length": len(m_mer),
                    "dec_in": dec_in,
                    "tgt": tgt_ids,
                    "smiles": c_smi,
                }
                if is_np:
                    merged_np_items.append(m_item)
                else:
                    merged_e180_items.append(m_item)

    log(
        f"[{name}][Todo4-MergedSpecSFT] built pools in {time.time() - t_u0:.1f}s | "
        f"merged_np={len(merged_np_items):,}, merged_e180={len(merged_e180_items):,} | "
        f"single_np={len(single_np_items):,}, single_e180={len(single_e180_items):,} | "
        f"snapped_exact_mass={n_exact_mass_snapped:,}"
    )

    # 2. Frozen full reference model for analytical KL(pi_theta || pi_ref) anchor
    ref_model = copy.deepcopy(raw_model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}

    # 3. Unfreeze top `unfreeze_top_enc_layers` PairwiseEncoder blocks + encoder_norm + pair scales + Cross-Attn + Upper Decoder
    n_enc = len(raw_model.encoder_layers)
    top_k_enc = max(1, int(getattr(cfg, "unfreeze_top_enc_layers", 2)))
    enc_start = max(0, n_enc - top_k_enc)
    n_dec = len(raw_model.smiles_decoder.blocks)
    half_dec = n_dec // 2

    enc_params, dec_fast_params, dec_slow_params = [], [], []
    for n_p, p in raw_model.named_parameters():
        p.requires_grad_(False)
        if n_p.startswith("encoder_layers."):
            l_idx = int(n_p.split(".")[1])
            if l_idx >= enc_start:
                p.requires_grad_(True)
                enc_params.append(p)
        elif n_p.startswith("encoder_norm.") or n_p in ("layer_pair_scale", "int_key_scale"):
            p.requires_grad_(True)
            enc_params.append(p)
        elif n_p.startswith("smiles_decoder."):
            if ".xattn." in n_p or ".ln_x." in n_p or n_p.endswith(".x_gate") or ".ln_f." in n_p or ".head." in n_p:
                p.requires_grad_(True)
                dec_fast_params.append(p)
            elif n_p.startswith("smiles_decoder.blocks."):
                b_idx = int(n_p.split(".")[2])
                if b_idx >= half_dec:
                    p.requires_grad_(True)
                    dec_slow_params.append(p)

    log(
        f"[{name}][Todo4-MergedSpecSFT] unfroze top {top_k_enc}/{n_enc} PairwiseEncoder layers "
        f"(enc_tensors={len(enc_params)}) + xattn/head ({len(dec_fast_params)}) + upper dec ({len(dec_slow_params)})"
    )

    u_opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": float(cfg.unfreeze_enc_lr), "weight_decay": 1e-2},
            {"params": dec_fast_params, "lr": float(cfg.unfreeze_dec_lr), "weight_decay": 1e-3},
            {"params": dec_slow_params, "lr": float(cfg.unfreeze_dec_lr) * 0.25, "weight_decay": 1e-3},
        ],
        betas=(0.9, 0.95),
    )
    total_steps = int(cfg.unfreeze_steps)
    warmup_s = max(10, int(round(0.10 * total_steps)))

    def _u_lr_sched(step_idx: int) -> float:
        if step_idx < warmup_s:
            return float(step_idx + 1) / float(warmup_s)
        prog = min(1.0, float(step_idx - warmup_s) / float(max(1, total_steps - warmup_s)))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

    u_sched = LambdaLR(u_opt, lr_lambda=_u_lr_sched)
    sft_ce = nn.CrossEntropyLoss(ignore_index=smiles_tokenizer.pad_idx)
    ema_state = {
        k: v.detach().cpu().clone().float() if v.is_floating_point() else v.detach().cpu().clone()
        for k, v in raw_model.state_dict().items()
    }
    u_history: List[dict] = []
    bs = int(cfg.unfreeze_batch_size)
    q_bs = max(1, bs // 4)
    acc_ce = acc_kl = 0.0
    acc_steps = 0
    all_trainable = enc_params + dec_fast_params + dec_slow_params

    for step in range(1, total_steps + 1):
        batch_items = []
        for pool_list, count in (
            (merged_np_items, q_bs),
            (merged_e180_items, q_bs),
            (single_np_items, q_bs),
            (single_e180_items, bs - 3 * q_bs),
        ):
            if pool_list and count > 0:
                idxs = rng.integers(0, len(pool_list), size=count)
                for ii in idxs:
                    batch_items.append(pool_list[int(ii)])
        if len(batch_items) < 4:
            continue
        rng.shuffle(batch_items)

        b = collate_spectral_batch(batch_items, pad_idx=smiles_tokenizer.pad_idx)
        feats = b["features"].to(device, non_blocking=True)
        mzs = b["mzs"].to(device, non_blocking=True)
        ints = b["intensities"].to(device, non_blocking=True)
        lens = b["lengths"].to(device, non_blocking=True)
        dec_in = b["decoder_input_ids"].to(device, non_blocking=True)
        tgts = b["target_ids"].to(device, non_blocking=True)

        raw_model.train()
        u_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            with torch.no_grad():
                ref_logits = ref_model(feats, mzs, ints, lens, dec_in)
                ref_lp = torch.log_softmax(ref_logits.float(), dim=-1)
            cur_logits = raw_model(feats, mzs, ints, lens, dec_in)
            cur_lp = torch.log_softmax(cur_logits.float(), dim=-1)
            ce_loss = sft_ce(cur_logits.float().reshape(-1, cur_logits.shape[-1]), tgts.reshape(-1))
            valid_m = (tgts != smiles_tokenizer.pad_idx).float()
            cur_p = torch.exp(cur_lp)
            tok_kl = (cur_p * (cur_lp - ref_lp)).sum(dim=-1).clamp(min=0.0)
            kl_loss = (tok_kl * valid_m).sum() / valid_m.sum().clamp(min=1.0)
            loss = ce_loss + float(cfg.unfreeze_kl_weight) * kl_loss

        if torch.isfinite(loss):
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=0.5)
            if torch.isfinite(grad_norm):
                u_opt.step()
                with torch.no_grad():
                    for b_blk in raw_model.smiles_decoder.blocks:
                        b_blk.x_gate.clamp_(min=-2.0, max=2.0)
                    for e_blk in raw_model.encoder_layers:
                        if hasattr(e_blk, "edge_val_gate"):
                            e_blk.edge_val_gate.clamp_(min=-2.0, max=2.0)
                    d_ema = 0.985 if step > warmup_s else 0.95
                    for k, v in raw_model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(d_ema).add_(v.detach().cpu().float(), alpha=(1.0 - d_ema))
                acc_ce += float(ce_loss.item())
                acc_kl += float(kl_loss.item())
                acc_steps += 1
        u_sched.step()

        if step % 40 == 0 or step == total_steps:
            d = max(1, acc_steps)
            rec = {
                "unfreeze_step": step,
                "ce_loss": round(acc_ce / d, 4),
                "kl_nats": round(acc_kl / d, 5),
                "elapsed_s": round(time.time() - t_u0, 1),
            }
            u_history.append(rec)
            log(f"[{name}][Todo4-SFT {step:3d}/{total_steps}] CE={rec['ce_loss']:.4f} | KL={rec['kl_nats']:.5f} | {rec['elapsed_s']:.1f}s")
            acc_ce = acc_kl = 0.0
            acc_steps = 0

    w_alpha = float(getattr(cfg, "unfreeze_wise_alpha", 0.65))
    with torch.no_grad():
        for k, p_ref in ref_state.items():
            if k in ema_state and ema_state[k].is_floating_point():
                ema_state[k].mul_(w_alpha).add_(p_ref.float(), alpha=(1.0 - w_alpha))
    del ref_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for p in raw_model.parameters():
        p.requires_grad_(True)
    raw_model.load_state_dict(ema_state)
    raw_model.eval()
    log(f"[{name}][Todo4-MergedSpecSFT] finished {total_steps} steps in {time.time() - t_u0:.1f}s (WiSE-FT alpha={w_alpha:.2f})!")
    return ema_state, u_history


def train_rlvr_grpo(
    raw_model: SpectralSmilesTransformer,
    train_dataset: MassSpecDataset,
    train_idx: np.ndarray,
    lib_arr: np.ndarray,
    key_arr: np.ndarray,
    smiles_arr: np.ndarray,
    smiles_tokenizer: SmilesTokenizer,
    cfg: S2SConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
    name: str,
) -> Tuple[Dict[str, torch.Tensor], List[dict]]:
    """Carbon-X-style Reinforcement Learning with Verifiable Chemical Rewards (RLVR) via GRPO."""
    t_rl0 = time.time()
    rng = np.random.default_rng(cfg.seed + 777)

    # 1. Build scaffold-diversified RLVR training pool (1-2 spectra per unique InChIKey-14, balanced NP + bioactive)
    valid_rl_rows = []
    seen_ik_counts: Dict[str, int] = {}
    shuffled_train = train_idx[rng.permutation(len(train_idx))]
    for r in shuffled_train:
        ik = str(key_arr[r])
        if seen_ik_counts.get(ik, 0) >= 2:
            continue
        smi = str(smiles_arr[r])
        if len(smi) > cfg.rlvr_max_gen_len - 2:
            continue
        seen_ik_counts[ik] = seen_ik_counts.get(ik, 0) + 1
        valid_rl_rows.append(int(r))
    valid_rl_rows_arr = np.asarray(valid_rl_rows, dtype=np.int64)
    np_mask = (lib_arr[valid_rl_rows_arr] != "enveda-180")
    np_rows = valid_rl_rows_arr[np_mask]
    e180_rows = valid_rl_rows_arr[~np_mask]
    log(f"[{name}][RLVR-GRPO] built scaffold-diversified pool: {len(valid_rl_rows_arr):,} spectra "
        f"(non-e180={len(np_rows):,}, e180={len(e180_rows):,}) | steps={cfg.rlvr_steps}, B={cfg.rlvr_batch_size}, G={cfg.rlvr_group_size}")

    rl_ds = MassSpecDataset(
        indices=valid_rl_rows_arr,
        features=train_dataset.features,
        offsets=train_dataset.offsets,
        lengths=train_dataset.lengths,
        mzs=train_dataset.mzs,
        ints=train_dataset.ints,
        smiles_arr=train_dataset.smiles_arr,
        max_peaks=cfg.max_peaks,
        min_peak_rel_int=cfg.min_peak_rel_int,
        min_keep_peaks=cfg.min_keep_peaks,
        feature_idx=cfg.feature_idx,
        scaler=train_dataset.scaler,
        smi_variants=train_dataset.smi_variants,
        bos_idx=smiles_tokenizer.bos_idx,
        eos_idx=smiles_tokenizer.eos_idx,
        ce_override=train_dataset.ce_override,
    )
    collate_fn = partial(collate_spectral_batch, pad_idx=smiles_tokenizer.pad_idx)

    # 1b. Optional multi-energy merged-spectrum RLVR groups (Todo 5: exp16_physics_fp_guided_rlvr_v7)
    merged_rl_groups: List[List[int]] = []
    merged_rl_is_np: List[bool] = []
    mer_frac = float(getattr(cfg, "rlvr_merged_spec_frac", 0.0))
    if mer_frac > 0.0:
        mol_groups: Dict[Tuple[str, int, int], List[int]] = {}
        for r in shuffled_train:
            ik = str(key_arr[r])
            smi = str(smiles_arr[r])
            if len(smi) > cfg.rlvr_max_gen_len - 2:
                continue
            rf_r = train_dataset.features[r]
            gkey = (ik, int(round(float(rf_r[0]))), int(round(float(rf_r[1]) * 5.0)))
            lst = mol_groups.setdefault(gkey, [])
            if len(lst) < 6:
                lst.append(int(r))
        for _, g_rows in mol_groups.items():
            if len(g_rows) < 2:
                continue
            r0 = g_rows[0]
            merged_rl_groups.append(g_rows)
            merged_rl_is_np.append(bool(lib_arr[r0] != "enveda-180"))
            if len(merged_rl_groups) >= 24000:
                break
        log(f"[{name}][RLVR-GRPO] indexed {len(merged_rl_groups):,} multi-energy merged-spectrum RLVR groups (frac={mer_frac:.2f})")
    merged_np_idx = np.flatnonzero(np.asarray(merged_rl_is_np, dtype=bool)) if merged_rl_groups else np.array([], dtype=np.int64)
    merged_e180_idx = np.flatnonzero(~np.asarray(merged_rl_is_np, dtype=bool)) if merged_rl_groups else np.array([], dtype=np.int64)

    def _build_merged_rl_item(g_rows: List[int]) -> Optional[Dict[str, Any]]:
        r0 = g_rows[0]
        smi0 = str(smiles_arr[r0])
        props0 = _get_rlvr_chem_props(smi0)
        if props0 is None:
            return None
        csmi0, _, mw0, _, _, _ = props0
        toks0 = smiles_tokenizer.tokenize(csmi0)[: cfg.rlvr_max_gen_len - 2]
        if len(toks0) < 3:
            return None
        tids0 = [smiles_tokenizer.token_to_id.get(t, smiles_tokenizer.unk_idx) for t in toks0]
        mzs_g, ints_g, rfs_g = [], [], []
        for r in g_rows:
            a_r = int(train_dataset.offsets[r])
            k_r = int(train_dataset.lengths[r])
            if k_r <= 0:
                continue
            mzs_g.append(train_dataset.mzs[a_r : a_r + k_r])
            ints_g.append(train_dataset.ints[a_r : a_r + k_r])
            rf = np.nan_to_num(np.array(train_dataset.features[r], dtype=np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
            if train_dataset.ce_override is not None:
                cev = float(train_dataset.ce_override[r])
                if math.isfinite(cev) and cev > 0.0:
                    rf[2] = cev
            if not math.isfinite(float(rf[2])) or float(rf[2]) <= 0.0:
                rf[2] = 35.0
            rfs_g.append(rf)
        if len(mzs_g) < 2:
            return None
        m_mer, i_mer = merge_molecule_peaks(mzs_g, ints_g, merge_tol_da=0.005, max_peaks=cfg.max_peaks or 128, min_rel_int=cfg.min_peak_rel_int)
        if len(m_mer) < 4:
            return None
        mean_rf = np.mean(np.stack(rfs_g, axis=0), axis=0)
        if abs(float(mean_rf[7]) - mw0) <= 0.050:
            mean_rf[1] = float(mean_rf[1]) + (mw0 - float(mean_rf[7]))
            mean_rf[7] = mw0
        feat_mer = mean_rf[cfg.feature_idx]
        if train_dataset.scaler is not None:
            feat_mer = train_dataset.scaler.transform(feat_mer)
        return {
            "features": torch.from_numpy(feat_mer),
            "mzs": torch.from_numpy(m_mer),
            "intensities": torch.from_numpy(i_mer),
            "length": len(m_mer),
            "dec_in": [smiles_tokenizer.bos_idx] + tids0,
            "tgt": tids0 + [smiles_tokenizer.eos_idx],
            "smiles": csmi0,
        }

    # 2. Frozen reference policy pi_ref for exact analytical full-vocabulary KL divergence
    unfreeze_enc_k = max(0, int(getattr(cfg, "rlvr_unfreeze_top_enc_layers", 0)))
    ref_model_full = None
    if unfreeze_enc_k > 0:
        ref_model_full = copy.deepcopy(raw_model).to(device).eval()
        for p in ref_model_full.parameters():
            p.requires_grad_(False)
        ref_decoder = ref_model_full.smiles_decoder
    else:
        ref_decoder = copy.deepcopy(raw_model.smiles_decoder).to(device).eval()
        for p in ref_decoder.parameters():
            p.requires_grad_(False)
    ref_full_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}

    # 3. Parameter groups: fast cross-attn/head + slow upper decoder blocks (+ optional top-K PairwiseEncoderLayer blocks for Backbone 2)
    n_dec_blocks = len(raw_model.smiles_decoder.blocks)
    half_blk = n_dec_blocks // 2
    n_enc_blocks = len(raw_model.encoder_layers)
    enc_start_blk = max(0, n_enc_blocks - unfreeze_enc_k)
    fast_params, slow_params, enc_params = [], [], []
    for n, p in raw_model.named_parameters():
        if not n.startswith("smiles_decoder."):
            if unfreeze_enc_k > 0:
                if n.startswith("encoder_layers."):
                    e_idx = int(n.split(".")[1])
                    if e_idx >= enc_start_blk:
                        p.requires_grad_(True)
                        enc_params.append(p)
                        continue
                elif (
                    n.startswith(("encoder_norm.", "pair_proj.", "edge_proj.", "tri_updater."))
                    or n in ("layer_pair_scale", "int_key_scale")
                    or n.endswith(".edge_val_gate")
                ):
                    p.requires_grad_(True)
                    enc_params.append(p)
                    continue
            p.requires_grad_(False)
            continue
        if ".xattn." in n or ".ln_x." in n or n.endswith(".x_gate") or ".ln_f." in n or ".head." in n:
            p.requires_grad_(True)
            fast_params.append(p)
        elif n.startswith("smiles_decoder.blocks."):
            b_idx = int(n.split(".")[2])
            if b_idx >= half_blk:
                p.requires_grad_(True)
                slow_params.append(p)
            else:
                p.requires_grad_(False)
        else:
            p.requires_grad_(False)

    trainable_keys = {n for n, p in raw_model.named_parameters() if p.requires_grad}
    log(f"[{name}][RLVR-GRPO] unfrozen_enc_top_k={unfreeze_enc_k} + lower {half_blk} dec frozen | "
        f"trainable tensors: fast={len(fast_params)} (xattn+head), slow={len(slow_params)} (upper dec), enc={len(enc_params)}")

    opt_groups = [
        {"params": fast_params, "lr": cfg.rlvr_lr, "weight_decay": 1e-3},
        {"params": slow_params, "lr": cfg.rlvr_lr * 0.20, "weight_decay": 1e-3},
    ]
    if enc_params:
        enc_lr_mult = float(getattr(cfg, "rlvr_enc_lr_mult", 0.35))
        opt_groups.append({"params": enc_params, "lr": cfg.rlvr_lr * enc_lr_mult, "weight_decay": 1e-3})
    rl_opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    warmup_s = max(8, int(round(0.10 * cfg.rlvr_steps)))

    def _rl_lr_sched(step_idx: int) -> float:
        if step_idx < warmup_s:
            return float(step_idx + 1) / float(warmup_s)
        prog = min(1.0, float(step_idx - warmup_s) / float(max(1, cfg.rlvr_steps - warmup_s)))
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))

    rl_sched = LambdaLR(rl_opt, lr_lambda=_rl_lr_sched)
    sft_criterion = nn.CrossEntropyLoss(ignore_index=smiles_tokenizer.pad_idx)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    ema_state = {k: v.detach().cpu().clone().float() if v.is_floating_point() else v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    vocab_size = len(smiles_tokenizer)
    pad_idx = smiles_tokenizer.pad_idx
    eos_idx = smiles_tokenizer.eos_idx
    G = cfg.rlvr_group_size
    B_target = cfg.rlvr_batch_size

    rl_history = []
    acc_reward = acc_valid = acc_m5 = acc_form = acc_tan = acc_frag = acc_fp6311 = acc_c2ms = acc_hit = acc_kl = acc_sft = 0.0
    acc_masked = acc_is_ratio = 0.0
    acc_steps = 0
    use_phys_fp = bool(getattr(cfg, "rlvr_use_physics_fp_reward", False))
    w_frag_rl = float(getattr(cfg, "rlvr_frag_weight", 0.55))
    w_frag_iso_rl = float(getattr(cfg, "rlvr_frag_iso_weight", 0.45))
    w_fp6311_rl = float(getattr(cfg, "rlvr_fp6311_weight", 0.55))
    use_c2ms_rl = bool(getattr(cfg, "rlvr_use_c2ms_reward", False))
    w_c2ms_rl = float(getattr(cfg, "rlvr_c2ms_weight", 0.85))
    w_c2ms_iso_rl = float(getattr(cfg, "rlvr_c2ms_iso_weight", 0.90))
    w_c2ms_nh_rl = float(getattr(cfg, "rlvr_c2ms_nohalluc_weight", 0.25))
    marlin_drop_p = float(getattr(cfg, "rlvr_marlin_peak_dropout_p", 0.0))
    marlin_drop_max = float(getattr(cfg, "rlvr_marlin_peak_drop_max", 0.25))
    use_sc = bool(getattr(cfg, "rlvr_use_score_centering", False))
    sc_low = float(getattr(cfg, "rlvr_is_clip_min", 0.25))
    sc_high = float(getattr(cfg, "rlvr_is_clip_max", 5.0))
    n_inner_ep = max(1, int(getattr(cfg, "rlvr_inner_epochs", 1))) if use_sc else 1
    rl_anc_t = float(getattr(cfg, "rlvr_anchor_temp", 0.45))
    if use_sc:
        log(
            f"[{name}][RLVR-GRPO] enabled Exact Full-Vocab Off-Policy Score Centering + Masked IS "
            f"(trl#7760 / arXiv:2609.20807): clip=[{sc_low:.2f}, {sc_high:.2f}], "
            f"inner_epochs={n_inner_ep}, anchor_T={rl_anc_t:.2f}"
        )

    c2ms_rl_net = None
    _c2ms_rl_cache: Dict[str, Any] = {}
    _c2ms_extract_fn = None
    _c2ms_prep_spec_fn = None
    _c2ms_collate_fn = None
    _c2ms_metrics_fn = None
    if use_c2ms_rl:
        c2ms_path_obj = _ensure_fpnet_dataset_file(getattr(cfg, "init_c2ms_path", None))
        if c2ms_path_obj is not None and c2ms_path_obj.exists():
            from lm.c2ms_linegraph import (
                collate_c2ms_records as _c2ms_collate_fn,
                compute_c2ms_spectral_metrics as _c2ms_metrics_fn,
                extract_c2ms_graph as _c2ms_extract_fn,
                load_c2ms_checkpoint as _load_c2ms_rl,
                prepare_entropy_weighted_spectrum as _c2ms_prep_spec_fn,
            )
            c2ms_rl_net = _load_c2ms_rl(c2ms_path_obj, device)
            c2ms_rl_net.eval()
            for p_c2 in c2ms_rl_net.parameters():
                p_c2.requires_grad_(False)
            log(f"[{name}][RLVR-GRPO] loaded frozen DualLineGraphC2MSNet reward simulator from {c2ms_path_obj} "
                f"(w_c2ms={w_c2ms_rl:.2f}, w_iso={w_c2ms_iso_rl:.2f}, w_nohalluc={w_c2ms_nh_rl:.2f})")
        else:
            raise RuntimeError(f"[{name}][RLVR-GRPO] rlvr_use_c2ms_reward=True but init_c2ms_path={getattr(cfg, 'init_c2ms_path', None)!r} missing!")

    def _infer_adduct_str(ion_m: float, add_delta: float) -> str:
        if ion_m > 0.5:
            cands = (
                (1.007276, "[M+H]+"),
                (18.033823, "[M+NH4]+"),
                (22.989221, "[M+Na]+"),
                (38.963158, "[M+K]+"),
                (-17.003289, "[M-H2O+H]+"),
            )
        else:
            cands = (
                (-1.007276, "[M-H]-"),
                (34.969402, "[M+Cl]-"),
                (44.998201, "[M+CH2O2-H]-"),
                (59.013851, "[M+C2H4O2-H]-"),
            )
        best_a = cands[0][1]
        best_d = abs(add_delta - cands[0][0])
        for d_ref, a_str in cands[1:]:
            dd = abs(add_delta - d_ref)
            if dd < best_d:
                best_d = dd
                best_a = a_str
        return best_a

    feat_scale_np = raw_model.feat_scale.detach().cpu().numpy().ravel()
    feat_median_np = raw_model.feat_median.detach().cpu().numpy().ravel()
    pos_shifts_rl = np.array([c + dh * _FRAG_H for c in (1.007276, 22.989221) for dh in _FRAG_H_SHIFTS], dtype=np.float64)
    neg_shifts_rl = np.array([-1.007276 + dh * _FRAG_H for dh in _FRAG_H_SHIFTS], dtype=np.float64)

    np_local_idx = np.flatnonzero(np_mask)
    e180_local_idx = np.flatnonzero(~np_mask)

    for step in range(1, cfg.rlvr_steps + 1):
        # Balanced batch sampling: single-energy + optional multi-energy merged spectra (50% NP/non-e180 + 50% e180)
        n_mer_b = int(round(mer_frac * B_target)) if merged_rl_groups else 0
        n_sin_b = max(2, B_target - n_mer_b)
        n_np_b = n_sin_b // 2 if len(np_local_idx) >= n_sin_b // 2 else len(np_local_idx)
        n_e180_b = n_sin_b - n_np_b
        chosen_local = []
        if n_np_b > 0:
            chosen_local.append(rng.choice(np_local_idx, size=n_np_b, replace=(len(np_local_idx) < n_np_b)))
        if n_e180_b > 0 and len(e180_local_idx) > 0:
            chosen_local.append(rng.choice(e180_local_idx, size=n_e180_b, replace=(len(e180_local_idx) < n_e180_b)))
        batch_local_idx = np.concatenate(chosen_local)
        rng.shuffle(batch_local_idx)

        batch_items = [rl_ds[int(idx)] for idx in batch_local_idx]
        if n_mer_b > 0 and merged_rl_groups:
            n_m_np = n_mer_b // 2 if len(merged_np_idx) >= n_mer_b // 2 else len(merged_np_idx)
            n_m_e180 = n_mer_b - n_m_np
            if n_m_np > 0:
                for mi in rng.choice(merged_np_idx, size=n_m_np, replace=(len(merged_np_idx) < n_m_np)):
                    m_it = _build_merged_rl_item(merged_rl_groups[int(mi)])
                    if m_it is not None:
                        batch_items.append(m_it)
            if n_m_e180 > 0 and len(merged_e180_idx) > 0:
                for mi in rng.choice(merged_e180_idx, size=n_m_e180, replace=(len(merged_e180_idx) < n_m_e180)):
                    m_it = _build_merged_rl_item(merged_rl_groups[int(mi)])
                    if m_it is not None:
                        batch_items.append(m_it)
        batch = collate_fn(batch_items)
        B = batch["features"].shape[0]

        features = batch["features"].to(device, non_blocking=True)
        mzs_clean = batch["mzs"].to(device, non_blocking=True)
        ints_clean = batch["intensities"].to(device, non_blocking=True)
        lengths_clean = batch["lengths"].to(device, non_blocking=True)
        dec_in = batch["decoder_input_ids"].to(device, non_blocking=True)
        targets = batch["target_ids"].to(device, non_blocking=True)
        gt_smiles = batch["targets"]["normalized_smiles"]

        # Optional MARLIN Sec 3.3 Symmetric Spectral Peak-Conditioning Noise (kept identical between Step A rollout & Step C IS update!)
        mzs = mzs_clean
        ints = ints_clean
        lengths = lengths_clean
        if marlin_drop_p > 0.0:
            mzs_pert = mzs_clean.clone()
            ints_pert = ints_clean.clone()
            for b_i in range(B):
                k_b = int(lengths_clean[b_i].item())
                if k_b > 8 and float(rng.random()) < marlin_drop_p:
                    rho = float(rng.uniform(0.08, max(0.10, marlin_drop_max)))
                    it_row = ints_pert[b_i, :k_b]
                    it_max = float(it_row.max().item())
                    if it_max > 0.0:
                        rel_it = (it_row / it_max).detach().cpu().numpy()
                        # Protect top base/major peaks (>= 35% base peak); drop minor peaks with intensity-inverse prob
                        drop_prob = np.where(rel_it >= 0.35, 0.0, rho * (1.25 - np.sqrt(np.clip(rel_it, 0.0, 1.0))))
                        keep_m = rng.random(k_b) >= drop_prob
                        if int(keep_m.sum()) >= 6:
                            jitter = np.exp(rng.normal(0.0, 0.07, size=k_b)).astype(np.float32)
                            new_it = it_row.detach().cpu().numpy() * jitter * keep_m.astype(np.float32)
                            ints_pert[b_i, :k_b] = torch.from_numpy(new_it).to(device)
            mzs = mzs_pert
            ints = ints_pert

        # Step A: Rollout generation with multi-temperature exploration (G trajectories per spectrum)
        raw_model.eval()
        sampler_probs = None
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                if use_sc:
                    gen_seqs, sampler_probs = raw_model.generate(
                        features, mzs, ints, lengths,
                        max_len=cfg.rlvr_max_gen_len,
                        num_samples=G,
                        temperature=cfg.sample_temperature,
                        top_p=cfg.sample_top_p,
                        return_logprobs=False,
                        multi_temp_schedule=True,
                        return_sampler_probs=True,
                        rl_stochastic_anchor=True,
                        rl_anchor_temp=rl_anc_t,
                    )
                else:
                    gen_seqs = raw_model.generate(
                        features, mzs, ints, lengths,
                        max_len=cfg.rlvr_max_gen_len,
                        num_samples=G,
                        temperature=cfg.sample_temperature,
                        top_p=cfg.sample_top_p,
                        return_logprobs=False,
                        multi_temp_schedule=True,
                    )
        # Ensure gen_seqs is (B, G, L_gen)
        if gen_seqs.dim() == 2:
            gen_seqs = gen_seqs.unsqueeze(1)
        if sampler_probs is not None and sampler_probs.dim() == 3:
            sampler_probs = sampler_probs.unsqueeze(1)
        gen_cpu = gen_seqs.cpu().tolist()
        # Use clean unperturbed peaks for physical & DualLineGraphC2MSNet reward evaluation!
        mzs_np_b = mzs_clean.detach().cpu().numpy()
        ints_np_b = ints_clean.detach().cpu().numpy()
        lens_np_b = lengths_clean.detach().cpu().numpy()
        feats_np_b = features.detach().cpu().numpy()

        # Pre-decode & pre-score all in-mass rollouts with frozen DualLineGraphC2MSNet in ONE batched GPU pass!
        decoded_props: List[List[Optional[tuple]]] = [[None] * G for _ in range(B)]
        c2ms_combo_mat = np.zeros((B, G), dtype=np.float32)
        c2ms_nh_mat = np.full((B, G), 0.5, dtype=np.float32)
        step_c2ms = 0.0
        step_c2ms_cnt = 0.0
        if use_c2ms_rl and c2ms_rl_net is not None:
            if len(_c2ms_rl_cache) > 60_000:
                _c2ms_rl_cache.clear()
            c2_records = []
            c2_targets_map: Dict[Tuple[int, str], List[int]] = {}
            c2_record_keys: List[Tuple[int, str]] = []
            for i in range(B):
                gt_p_i = _get_rlvr_chem_props(gt_smiles[i])
                if gt_p_i is None:
                    continue
                gt_mw_i = gt_p_i[2]
                k_i = int(lens_np_b[i])
                if k_i < 2:
                    continue
                raw_f_i = feats_np_b[i] * feat_scale_np + feat_median_np
                ion_m_i = float(raw_f_i[0])
                prec_i = max(float(raw_f_i[1]), 50.0)
                ce_i = float(raw_f_i[2]) if (len(raw_f_i) >= 8 and math.isfinite(float(raw_f_i[2])) and float(raw_f_i[2]) > 0.0) else 35.0
                add_d_i = float(raw_f_i[6]) if len(raw_f_i) >= 8 else float(raw_f_i[5])
                add_s_i = _infer_adduct_str(ion_m_i, add_d_i)
                omz_i, op_i = _c2ms_prep_spec_fn(mzs_np_b[i, :k_i], ints_np_b[i, :k_i], max_peaks=c2ms_rl_net.cfg.max_obs_peaks)
                for g in range(G):
                    pr = _get_rlvr_chem_props(smiles_tokenizer.decode(gen_cpu[i][g]))
                    decoded_props[i][g] = pr
                    if pr is None or abs(pr[2] - gt_mw_i) > 0.015:
                        continue
                    cs_g = pr[0]
                    if (i, cs_g) in c2_targets_map:
                        c2_targets_map[(i, cs_g)].append(g)
                        continue
                    if cs_g not in _c2ms_rl_cache:
                        _c2ms_rl_cache[cs_g] = _c2ms_extract_fn(
                            cs_g,
                            max_atoms=c2ms_rl_net.cfg.max_atoms,
                            max_bonds=c2ms_rl_net.cfg.max_bonds,
                            max_frags=c2ms_rl_net.cfg.max_frags,
                        )
                    g_dict = _c2ms_rl_cache[cs_g]
                    if g_dict is None:
                        continue
                    c2_targets_map[(i, cs_g)] = [g]
                    c2_record_keys.append((i, cs_g))
                    c2_records.append({
                        "graph": g_dict,
                        "obs_mz": omz_i,
                        "obs_p": op_i,
                        "adduct": add_s_i,
                        "ion_mode": 1.0 if ion_m_i > 0.5 else -1.0,
                        "prec_mz": prec_i,
                        "ce_ev": ce_i,
                    })
            if c2_records:
                with torch.no_grad():
                    for st_c in range(0, len(c2_records), 128):
                        sub_recs = c2_records[st_c:st_c + 128]
                        sub_keys = c2_record_keys[st_c:st_c + 128]
                        c2_b = _c2ms_collate_fn(sub_recs)
                        c2_gpu = {k: v.to(device, non_blocking=True) for k, v in c2_b.items()}
                        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                            lq = c2ms_rl_net(c2_gpu)
                        m_out = _c2ms_metrics_fn(lq.float(), c2_gpu)
                        cb_np = m_out["combo_score"].detach().cpu().numpy()
                        nh_np = m_out["non_halluc"].detach().cpu().numpy()
                        for r_idx, rk in enumerate(sub_keys):
                            i_k, _ = rk
                            for g_slot in c2_targets_map[rk]:
                                c2ms_combo_mat[i_k, g_slot] = float(cb_np[r_idx])
                                c2ms_nh_mat[i_k, g_slot] = float(nh_np[r_idx])
        else:
            for i in range(B):
                for g in range(G):
                    decoded_props[i][g] = _get_rlvr_chem_props(smiles_tokenizer.decode(gen_cpu[i][g]))

        # Step B: Verifiable Chemical + Spectral Physics Reward & Chemically-Aware Group Relative Advantage
        rewards = np.zeros((B, G), dtype=np.float32)
        advs = np.zeros((B, G), dtype=np.float32)
        step_valid = step_m5 = step_form = step_tan = step_frag = step_fp6311 = step_hit = 0.0

        for i in range(B):
            gt_s = gt_smiles[i]
            gt_props = _get_rlvr_chem_props(gt_s)
            if gt_props is None:
                continue
            gt_csmi, gt_ik14, gt_mw, gt_form, gt_fp, gt_scaf = gt_props
            seen_false_ik: Dict[str, int] = {}
            is_false_dup = np.zeros(G, dtype=bool)
            is_in_mass_unique = np.zeros(G, dtype=bool)
            in_mass_mask = np.zeros(G, dtype=bool)
            group_frag_scores = np.zeros(G, dtype=np.float32)
            group_hit = False

            gt_bits_6311 = None
            gt_sum_6311 = 0.0
            gt_fg_6311 = None
            gt_fg_sum = 0.0
            q_sub_i = None
            iw_sub_i = None
            ns_sub_i = 0
            npk_sub_i = 0
            if use_phys_fp:
                gt_bits_6311 = np.unpackbits(compute_packed_fp_6311(gt_csmi))[:_FP6311_DIM].astype(np.float32)
                gt_sum_6311 = float(gt_bits_6311.sum())
                gt_fg_6311 = gt_bits_6311[4608:]
                gt_fg_sum = float(gt_fg_6311.sum())
                k_i = int(lens_np_b[i])
                if k_i >= 2:
                    m_i = mzs_np_b[i, :k_i].astype(np.float64)
                    it_i = ints_np_b[i, :k_i].astype(np.float64)
                    sub_m_mask = (m_i >= 25.0) & (m_i < gt_mw - 12.0) & (it_i > 0.0)
                    if int(sub_m_mask.sum()) >= 1:
                        mz_s_i = m_i[sub_m_mask]
                        it_s_i = it_i[sub_m_mask]
                        tot_s_i = float(it_s_i.sum())
                        if tot_s_i > 0.0:
                            iw_sub_i = it_s_i / tot_s_i
                            sh_i = pos_shifts_rl if float(feats_np_b[i, 0]) >= -0.5 else neg_shifts_rl
                            ns_sub_i = len(sh_i)
                            npk_sub_i = len(mz_s_i)
                            q_sub_i = (mz_s_i[None, :] - sh_i[:, None]).ravel()

            for g in range(G):
                p_props = decoded_props[i][g]
                if p_props is None:
                    rewards[i, g] = -1.00
                    continue
                step_valid += 1.0
                c_smi, ik14, mw, form, fp, scaf = p_props
                dm = abs(mw - gt_mw)
                if dm <= 0.005:
                    step_m5 += 1.0
                if form == gt_form:
                    step_form += 1.0
                tan = float(DataStructs.TanimotoSimilarity(fp, gt_fp))
                step_tan += tan

                # Strictly Mass-Gated Verifiable Chemical Reward Hierarchy
                if dm > 0.050:
                    # Physically impossible precursor mass: strictly negative reward, zero structural credit
                    rewards[i, g] = -0.35 - 0.15 * min(math.log1p(dm), 3.0)
                    continue
                if dm > 0.015:
                    # Outer mass window (15-50 mDa): small base + 25%-gated structural credit
                    r_sc = 0.25 if (scaf and scaf == gt_scaf) else 0.0
                    rewards[i, g] = 0.15 + 0.25 * (tan + r_sc)
                    continue

                # Sub-Dalton Isomer Window (dm <= 15 mDa): full structural + spectral physics + C2MS + exact-isomer verification
                in_mass_mask[g] = True
                r_mass = 0.50 * math.exp(-dm / 0.0035) + (0.35 if dm <= 0.0025 else 0.0)
                r_form = 0.50 if form == gt_form else 0.0
                r_scaf = 0.40 if (scaf and scaf == gt_scaf) else 0.0
                r_struct = 1.20 * tan + r_scaf
                r_phys_fp = 0.0
                if use_phys_fp:
                    # 1. 6,311-Bit Multi-Scale Substructure Fingerprint Alignment
                    p_bits = np.unpackbits(compute_packed_fp_6311(c_smi))[:_FP6311_DIM].astype(np.float32)
                    dot_all = float(np.dot(p_bits, gt_bits_6311))
                    tan_6311 = dot_all / max(float(p_bits.sum()) + gt_sum_6311 - dot_all, 1.0)
                    p_fg = p_bits[4608:]
                    dot_fg = float(np.dot(p_fg, gt_fg_6311))
                    tan_fg = dot_fg / max(float(p_fg.sum()) + gt_fg_sum - dot_fg, 1.0)
                    fp6311_comb = 0.60 * tan_6311 + 0.40 * tan_fg
                    step_fp6311 += fp6311_comb

                    # 2. Numba 2-Bond Union-Find Fragment Cleavage Physics
                    frag_sub_g = 0.0
                    if q_sub_i is not None and iw_sub_i is not None:
                        lv_info = compute_fragment_levels_v2(c_smi)
                        if lv_info is not None:
                            _, k1_arr, k2_arr, _ = lv_info
                            best_f = np.zeros(npk_sub_i, dtype=np.float64)
                            for arr, wt in ((k1_arr, 1.0), (k2_arr, 0.65)):
                                if len(arr) == 0:
                                    continue
                                a_idx = np.searchsorted(arr, q_sub_i - 0.005, "left")
                                b_idx = np.searchsorted(arr, q_sub_i + 0.005, "right")
                                hit_f = (b_idx > a_idx).reshape(ns_sub_i, npk_sub_i).any(axis=0)
                                best_f = np.where(hit_f & (wt > best_f), wt, best_f)
                            frag_sub_g = float(iw_sub_i @ best_f)
                    group_frag_scores[g] = frag_sub_g
                    step_frag += frag_sub_g
                    r_phys_fp = w_fp6311_rl * fp6311_comb + w_frag_rl * frag_sub_g

                r_c2ms = 0.0
                if use_c2ms_rl:
                    c2_cb = float(c2ms_combo_mat[i, g])
                    c2_nh = float(c2ms_nh_mat[i, g])
                    step_c2ms += c2_cb
                    step_c2ms_cnt += 1.0
                    r_c2ms = w_c2ms_rl * c2_cb + w_c2ms_nh_rl * (c2_nh - 0.50)

                r_exact = 0.0
                dup_pen = 0.0

                if ik14 == gt_ik14:
                    group_hit = True
                    r_exact = 3.00 if c_smi == gt_csmi else 2.50
                else:
                    prev_cnt = seen_false_ik.get(ik14, 0)
                    seen_false_ik[ik14] = prev_cnt + 1
                    if prev_cnt >= 1:
                        dup_pen = -0.45 * min(prev_cnt, 3)
                        is_false_dup[g] = True
                    else:
                        is_in_mass_unique[g] = True

                rewards[i, g] = 0.25 + r_mass + r_form + r_struct + r_phys_fp + r_c2ms + r_exact + dup_pen

            # Add isomer-relative 2-bond cleavage & DualLineGraphC2MSNet cycle-consistency advantage across in-mass rollouts
            n_in_m = int(in_mass_mask.sum())
            max_in_c2ms = float(c2ms_combo_mat[i, in_mass_mask].max()) if (use_c2ms_rl and n_in_m >= 2) else 0.0
            if use_phys_fp and n_in_m >= 2:
                mean_in_frag = float(group_frag_scores[in_mass_mask].mean())
                for g in range(G):
                    if in_mass_mask[g] and not is_false_dup[g]:
                        rewards[i, g] += w_frag_iso_rl * (float(group_frag_scores[g]) - mean_in_frag)
            if use_c2ms_rl and n_in_m >= 2:
                mean_in_c2ms = float(c2ms_combo_mat[i, in_mass_mask].mean())
                for g in range(G):
                    if in_mass_mask[g] and not is_false_dup[g]:
                        rewards[i, g] += w_c2ms_iso_rl * (float(c2ms_combo_mat[i, g]) - mean_in_c2ms)

            if group_hit:
                step_hit += 1.0

            r_row = rewards[i]
            r_std = float(r_row.std())
            if r_std >= 1e-3:
                r_mean = float(r_row.mean())
                r_max = float(r_row.max())
                raw_a = np.clip((r_row - r_mean) / (r_std + 1e-4), -3.0, 3.0)
                for g in range(G):
                    a_val = float(raw_a[g])
                    if is_false_dup[g]:
                        # Duplicate false isomer: suppress redundant repetition
                        a_val = min(a_val, -0.25) * 0.75
                    elif a_val < 0.0:
                        if is_in_mass_unique[g]:
                            if g == 0 and r_max > r_row[0] + 0.15:
                                a_val = max(a_val * 0.45, -0.75)
                            elif use_c2ms_rl and n_in_m >= 2 and (max_in_c2ms - float(c2ms_combo_mat[i, g])) >= 0.06:
                                # Regioisomer contrast: gently down-weight isomers whose C2MS forward simulation clearly disagrees with obs spectrum
                                a_val = max(a_val * 0.40, -0.55)
                            else:
                                a_val = 0.0
                        else:
                            # Off-mass (dm > 15 mDa) or invalid SMILES: full negative penalty
                            a_val = a_val * 0.80
                    advs[i, g] = a_val

        # Step C: Differentiable GRPO Policy Loss + Exact Full-Vocab KL + SFT Anchor
        L_gen = gen_seqs.shape[2]
        if L_gen <= 1:
            continue
        flat_seqs = gen_seqs.reshape(B * G, L_gen).clone()
        # Cleanly mask tokens after the first EOS with pad_idx
        is_eos = (flat_seqs[:, 1:] == eos_idx)
        eos_cumsum = torch.cumsum(is_eos.long(), dim=1)
        after_first_eos = (eos_cumsum > 1) | ((eos_cumsum == 1) & (~is_eos))
        rl_targets = flat_seqs[:, 1:].masked_fill(after_first_eos, pad_idx).contiguous()
        rl_dec_in = flat_seqs[:, :-1].masked_fill(after_first_eos, pad_idx).contiguous()
        valid_mask = (rl_targets != pad_idx).float()
        seq_lens = valid_mask.sum(dim=1).clamp(min=1.0)
        adv_tensor = torch.from_numpy(advs.reshape(B * G)).to(device)
        if use_sc and sampler_probs is not None:
            q_rollout = sampler_probs.reshape(B * G, L_gen - 1, vocab_size).float().detach()
            q_act = q_rollout.gather(-1, rl_targets.unsqueeze(-1)).squeeze(-1)
        else:
            q_rollout = None
            q_act = None

        raw_model.train()

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                if ref_model_full is not None:
                    ref_mem, ref_pad = ref_model_full.encode(features, mzs, ints, lengths)
                    ref_logits = ref_decoder(rl_dec_in, mem=ref_mem.repeat_interleave(G, dim=0), mem_pad=ref_pad.repeat_interleave(G, dim=0))
                    memory = None
                    src_key_padding_mask = None
                    mem_rep = None
                    pad_rep = None
                else:
                    memory, src_key_padding_mask = raw_model.encode(features, mzs, ints, lengths)
                    mem_rep = memory.repeat_interleave(G, dim=0)
                    pad_rep = src_key_padding_mask.repeat_interleave(G, dim=0)
                    ref_logits = ref_decoder(rl_dec_in, mem=mem_rep, mem_pad=pad_rep)
                log_ref = F.log_softmax(ref_logits.float(), dim=-1)

        step_updated = False
        step_masked_pct = 0.0
        step_is_ratio = 1.0
        kl_loss = torch.zeros((), device=device)
        sft_loss = torch.zeros((), device=device)

        for inner_ep in range(n_inner_ep):
            rl_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                if unfreeze_enc_k > 0:
                    memory_cur, pad_cur = raw_model.encode(features, mzs, ints, lengths)
                    mem_rep_cur = memory_cur.repeat_interleave(G, dim=0)
                    pad_rep_cur = pad_cur.repeat_interleave(G, dim=0)
                else:
                    memory_cur, pad_cur = memory, src_key_padding_mask
                    mem_rep_cur, pad_rep_cur = mem_rep, pad_rep

                sft_logits = raw_model.smiles_decoder(dec_in, mem=memory_cur, mem_pad=pad_cur)
                sft_loss = sft_criterion(sft_logits.float().reshape(-1, vocab_size), targets.reshape(-1))

                pi_logits = raw_model.smiles_decoder(rl_dec_in, mem=mem_rep_cur, mem_pad=pad_rep_cur).float()
                log_pi = F.log_softmax(pi_logits, dim=-1)
                pi_probs = torch.exp(log_pi)

                # Exact analytical categorical KL(pi_theta || pi_ref) over the SMILES vocabulary
                kl_tok = (pi_probs * (log_pi - log_ref)).sum(dim=-1).clamp(min=0.0)
                kl_seq = (kl_tok * valid_mask).sum(dim=1) / seq_lens
                kl_loss = kl_seq.mean()

                action_log_pi = log_pi.gather(-1, rl_targets.unsqueeze(-1)).squeeze(-1)
                if use_sc and q_rollout is not None and q_act is not None:
                    # Exact Full-Vocabulary Off-Policy Score Centering + Masked Importance Sampling
                    # (AsyncGRPO Score Centering, arXiv:2609.20807 / huggingface/trl#7760; exact tail == 0 for |V|=307)
                    with torch.no_grad():
                        p_det = pi_probs.detach()
                        in_bounds_v = (q_rollout > 1e-12) & (p_det >= sc_low * q_rollout) & (p_det <= sc_high * q_rollout)
                        head = torch.where(in_bounds_v, p_det, torch.zeros_like(p_det))
                        p_act_det = action_log_pi.detach().exp()
                        coef_1 = torch.where(
                            q_act > 1e-12,
                            p_act_det / q_act.clamp(min=1e-12),
                            torch.zeros_like(q_act),
                        )
                        is_masked = (q_act <= 1e-12) | (coef_1 < sc_low) | (coef_1 > sc_high)
                        weight = torch.where(is_masked, torch.zeros_like(coef_1), coef_1)
                        valid_cnt = valid_mask.sum().clamp(min=1.0)
                        step_masked_pct = 100.0 * float((is_masked.float() * valid_mask).sum().item() / valid_cnt.item())
                        step_is_ratio = float(((weight * valid_mask).sum() / valid_cnt).item())
                    correction = (head * log_pi).sum(dim=-1)
                    per_tok_sc = -adv_tensor.unsqueeze(1) * (weight * action_log_pi - correction)
                    pg_loss = ((per_tok_sc * valid_mask).sum(dim=1) / seq_lens).mean()
                else:
                    # Legacy on-policy clipped GRPO surrogate loss
                    seq_log_pi = (action_log_pi * valid_mask).sum(dim=1) / seq_lens
                    ratio = torch.exp((seq_log_pi - seq_log_pi.detach()).clamp(-2.0, 2.0))
                    surr1 = ratio * adv_tensor
                    surr2 = torch.clamp(ratio, 0.85, 1.15) * adv_tensor
                    pg_loss = -torch.min(surr1, surr2).mean()

                eff_kl_beta = cfg.rlvr_kl_beta * (3.0 if float(kl_loss.detach().item()) > 0.020 else 1.0)
                total_loss = pg_loss + eff_kl_beta * kl_loss + cfg.rlvr_sft_weight * sft_loss

            if not torch.isfinite(total_loss):
                rl_opt.zero_grad(set_to_none=True)
                break

            scaler.scale(total_loss).backward()
            scaler.unscale_(rl_opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in raw_model.parameters() if p.requires_grad],
                max_norm=0.5,
            )
            if torch.isfinite(grad_norm):
                scaler.step(rl_opt)
                scaler.update()
                with torch.no_grad():
                    for b_blk in raw_model.smiles_decoder.blocks:
                        b_blk.x_gate.clamp_(min=-2.0, max=2.0)
                    for e_blk in raw_model.encoder_layers:
                        if hasattr(e_blk, "edge_val_gate"):
                            e_blk.edge_val_gate.clamp_(min=-2.0, max=2.0)
                step_updated = True
            else:
                rl_opt.zero_grad(set_to_none=True)
                scaler.update()
                break

        if step_updated:
            with torch.no_grad():
                # Update EMA shadow weights once per rollout step (only on trainable tensors; frozen weights stay bit-identical!)
                tau = cfg.rlvr_ema_decay if step > warmup_s else 0.95
                for k, v in raw_model.state_dict().items():
                    if k not in trainable_keys:
                        continue
                    v_cpu = v.detach().cpu()
                    if v_cpu.is_floating_point():
                        ema_state[k].mul_(tau).add_(v_cpu.float(), alpha=(1.0 - tau))
                    else:
                        ema_state[k].copy_(v_cpu)
        rl_sched.step()

        acc_reward += float(rewards.mean())
        acc_valid += 100.0 * step_valid / float(B * G)
        acc_m5 += 100.0 * step_m5 / max(1.0, step_valid)
        acc_form += 100.0 * step_form / max(1.0, step_valid)
        acc_tan += step_tan / max(1.0, step_valid)
        acc_frag += step_frag / max(1.0, step_valid)
        acc_fp6311 += step_fp6311 / max(1.0, step_valid)
        acc_c2ms += (step_c2ms / max(1.0, step_c2ms_cnt)) if step_c2ms_cnt > 0 else 0.0
        acc_hit += 100.0 * step_hit / float(B)
        acc_kl += float(kl_loss.item())
        acc_sft += float(sft_loss.item())
        acc_masked += step_masked_pct
        acc_is_ratio += step_is_ratio
        acc_steps += 1

        if step % 20 == 0 or step == cfg.rlvr_steps:
            d = max(1, acc_steps)
            rec = {
                "rlvr_step": step,
                "mean_reward": round(acc_reward / d, 4),
                "valid_pct": round(acc_valid / d, 2),
                "mass5mDa_pct": round(acc_m5 / d, 2),
                "formula_pct": round(acc_form / d, 2),
                "mean_tanimoto": round(acc_tan / d, 4),
                "mean_frag_v2": round(acc_frag / d, 4),
                "mean_fp6311": round(acc_fp6311 / d, 4),
                "mean_c2ms": round(acc_c2ms / d, 4),
                "group_hit_pct": round(acc_hit / d, 2),
                "kl_nats": round(acc_kl / d, 5),
                "sft_loss": round(acc_sft / d, 4),
                "is_masked_pct": round(acc_masked / d, 2),
                "mean_is_weight": round(acc_is_ratio / d, 4),
                "elapsed_s": round(time.time() - t_rl0, 1),
            }
            rl_history.append(rec)
            sc_extra = f" | IS={rec['mean_is_weight']:.3f} (mask={rec['is_masked_pct']:.1f}%)" if use_sc else ""
            c2_extra = f" | C2MS={rec['mean_c2ms']:.3f}" if use_c2ms_rl else ""
            log(f"[{name}][RLVR {step:3d}/{cfg.rlvr_steps}] R={rec['mean_reward']:+.3f} | "
                f"GroupHit={rec['group_hit_pct']:4.1f}% | Mass5mDa={rec['mass5mDa_pct']:4.1f}% | "
                f"Form={rec['formula_pct']:4.1f}% | Tan={rec['mean_tanimoto']:.3f} | "
                f"FragV2={rec['mean_frag_v2']:.3f} | FP6311={rec['mean_fp6311']:.3f}{c2_extra} | "
                f"KL={rec['kl_nats']:.4f}{sc_extra} | {rec['elapsed_s']:.1f}s")
            acc_reward = acc_valid = acc_m5 = acc_form = acc_tan = acc_frag = acc_fp6311 = acc_c2ms = acc_hit = acc_kl = acc_sft = 0.0
            acc_masked = acc_is_ratio = 0.0
            acc_steps = 0

    w_rl_alpha = float(getattr(cfg, "rlvr_wise_alpha", 0.65))
    with torch.no_grad():
        for k, p_ref in ref_full_state.items():
            if k in trainable_keys and k in ema_state and ema_state[k].is_floating_point():
                ema_state[k].mul_(w_rl_alpha).add_(p_ref.float(), alpha=(1.0 - w_rl_alpha))

    del ref_decoder
    if ref_model_full is not None:
        del ref_model_full
    if c2ms_rl_net is not None:
        del c2ms_rl_net
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for p in raw_model.parameters():
        p.requires_grad_(True)
    raw_model.load_state_dict(ema_state)
    raw_model.eval()
    log(f"[{name}][RLVR-GRPO] finished {cfg.rlvr_steps} steps in {time.time() - t_rl0:.1f}s; loaded Physics+FP WiSE-EMA policy (alpha={w_rl_alpha:.2f})!")
    return ema_state, rl_history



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
    use_repair = bool(getattr(cfg, "use_mass_delta_repair", False))
    if use_repair:
        active_pool = [(ik, e) for ik, e in pool.items() if float(e.get("votes", 1.0)) > 0.0 and ik not in exclude]
        direct_pool = [(ik, e) for ik, e in active_pool if not e.get("is_repaired", False)]
        ref_pool = direct_pool if direct_pool else active_pool
    else:
        active_pool = [
            (ik, e) for ik, e in pool.items()
            if float(e.get("votes", 1.0)) > 0.0 and not e.get("is_repaired", False) and ik not in exclude
        ]
        direct_pool = active_pool
        ref_pool = active_pool
    vmax = max((float(e["votes"]) for _, e in ref_pool), default=1.0)
    vmax = max(vmax, 1e-6)

    use_cmp = bool(getattr(cfg, "use_continuous_mass_prior", False))
    use_tf = bool(getattr(cfg, "use_teacher_forced_rescoring", False))
    use_frag = bool(getattr(cfg, "use_fragment_reranker", False))
    use_mbr_lm = bool(getattr(cfg, "use_mbr_lm_reranker", False))
    use_fp = bool(getattr(cfg, "use_substructure_fp_reranker", False))
    use_c2ms = bool(getattr(cfg, "use_c2ms_reranker", False))
    cycle_prom_margin = float(getattr(cfg, "cycle_promote_margin", 99.0))

    def _cycle_ev(e):
        return (
            0.50 * float(e.get("c2ms_combo", 0.0))
            + 0.35 * float(e.get("fp_comb_raw", 0.0))
            + 0.15 * float(e.get("frag_v2_sub", 0.0))
        )

    if not (use_cmp or use_tf or use_frag or use_mbr_lm or use_fp or use_c2ms):
        tiers = getattr(cfg, "mass_tiers_da", (0.0025, 0.010, cfg.mass_tol_da))
        def _score_scalar(e):
            return float(e["votes"]) / float(vmax)
        def _score_entry(kv):
            ik, e = kv
            return (
                -(float(e["votes"]) / float(vmax) + lib_boost(lib_sim.get(ik, 0.0), lw)),
                -_cand_lse(e),
                -float(e["lp"]) / max(1e-6, float(e["votes"])),
            )
        entries = [(ik, e) for ik, e in sorted(active_pool, key=_score_entry)]
    else:
        tiers = (0.0025, 0.0060, 0.0150, cfg.mass_tol_da) if use_cmp else getattr(cfg, "mass_tiers_da", (0.0025, 0.010, cfg.mass_tol_da))
        sig_m = max(float(getattr(cfg, "mass_sigma_da", 0.0035)), 1e-4)
        w_m = float(getattr(cfg, "mass_prior_weight", 0.35))
        w_bp = float(getattr(cfg, "best_prob_weight", 0.75))
        w_tf_p = float(getattr(cfg, "tf_prob_weight", 0.85))
        w_tf_lp = float(getattr(cfg, "tf_mean_lp_weight", 0.25))
        w_frag = float(getattr(cfg, "frag_rerank_weight", 0.35))
        w_fp = float(getattr(cfg, "fp_rerank_weight", 0.25))
        w_c2ms = float(getattr(cfg, "c2ms_rerank_weight", 3.25)) if use_c2ms else 0.0
        w_lm = float(getattr(cfg, "lm_prior_weight", 0.35))
        w_lm_min = float(getattr(cfg, "lm_min_tok_weight", 0.12))
        w_mbr_t = float(getattr(cfg, "mbr_tan_weight", 0.28))
        w_mbr_s = float(getattr(cfg, "mbr_scaf_weight", 0.14))
        w_sup = float(getattr(cfg, "repair_sup_weight", 0.02)) if use_repair else 0.0
        w_rep_pen = float(getattr(cfg, "repair_penalty", 0.25))
        w_rep_par = float(getattr(cfg, "repair_parent_weight", 0.35))
        w_rep_fp = float(getattr(cfg, "repair_fp_weight", 0.45))
        w_rep_frag = float(getattr(cfg, "repair_frag_weight", 0.35))
        w_rep_c2ms = float(getattr(cfg, "repair_c2ms_weight", 0.25)) if use_c2ms else 0.0
        use_foam = bool(getattr(cfg, "use_foam_opt", False))
        foam_pen = float(getattr(cfg, "foam_penalty", 0.15))
        foam_lp_w = float(getattr(cfg, "foam_lp_weight", 0.08))
        foam_max_k = int(getattr(cfg, "foam_max_k", 6))
        foam_r1_dir_p = float(getattr(cfg, "foam_allow_r1_dir_tf_p", 0.020))
        tf_pmax = max((float(e.get("tf_prob_mean", 0.0)) for _, e in ref_pool), default=0.0)
        tf_pmax = max(tf_pmax, 1e-6)

        def _score_scalar(e, ik=None):
            s = float(e["votes"]) / float(vmax) + float(e.get("pol_agree_score", 0.0)) + (lib_boost(lib_sim.get(ik, 0.0), lw) if ik is not None else 0.0)
            best_lp = float(e.get("best_lp", e["lp"] / max(1e-6, float(e["votes"]))))
            if use_cmp:
                s += w_bp * math.exp(max(best_lp, -25.0))
                if have_mass:
                    dm = abs(float(e["mass"]) - float(neutral_mass))
                    s -= w_m * min((dm / sig_m) ** 2, 16.0)
            if use_tf and "tf_prob_mean" in e:
                p_mean = float(e["tf_prob_mean"])
                p_geom = float(e["tf_geom_prob"])
                p_rel = min(1.5, p_mean / tf_pmax) if use_repair else (p_mean / tf_pmax)
                lp_norm = (max(float(e["tf_mean_lp"]), -15.0) + 15.0) / 15.0
                s += w_tf_p * (0.45 * p_rel + 0.35 * p_mean + 0.20 * p_geom)
                s += w_tf_lp * lp_norm
            if use_frag and "frag_score" in e:
                s += w_frag * float(e["frag_score"])
            if use_fp and "fp_score" in e:
                s += w_fp * float(e["fp_score"])
            if use_c2ms and w_c2ms != 0.0 and "c2ms_iso_z" in e:
                ug_c = float(e.get("unc_gate", 1.0))
                s += w_c2ms * ug_c * (
                    0.50 * float(e.get("c2ms_iso_gap", 0.0))
                    + 0.50 * float(e.get("c2ms_iso_z", 0.0))
                )
            if use_mbr_lm and "mbr_tan_rel" in e:
                ug = float(e.get("unc_gate", 1.0))
                s += ug * (
                    w_lm * float(e.get("lm_mean_rel", 0.0))
                    + w_lm_min * float(e.get("lm_min_rel", 0.0))
                    + w_mbr_t * float(e.get("mbr_tan_rel", 0.0))
                    + w_mbr_s * float(e.get("mbr_scaf", 0.0))
                )
            if use_repair:
                sup_v = float(e.get("repair_support_votes", 0.0)) + 0.70 * float(e.get("regio_support_votes", 0.0))
                if sup_v > 0.0 and w_sup > 0.0:
                    ug = float(e.get("unc_gate", 1.0))
                    s += ug * w_sup * min(1.5, sup_v / vmax)
                if e.get("is_repaired", False):
                    s += (
                        w_rep_par * float(e.get("parent_strength", 0.0))
                        + w_rep_frag * float(e.get("frag_v2_sub", 0.0))
                        + w_rep_fp * float(e.get("fp_comb_raw", 0.0))
                        + w_rep_c2ms * float(e.get("c2ms_combo", 0.0))
                    )
                    s -= w_rep_pen
                    if use_foam and e.get("from_foam", False):
                        s += foam_lp_w * (max(float(e.get("tf_mean_lp", -18.0)), -18.0) + 11.0) - foam_pen
            return s

        def _score_entry(kv):
            ik, e = kv
            best_lp = float(e.get("best_lp", e["lp"] / max(1e-6, float(e["votes"]))))
            return (-_score_scalar(e, ik), -_cand_lse(e), -best_lp)

        entries = [(ik, e) for ik, e in sorted(active_pool, key=_score_entry)]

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

    if have_mass and use_repair:
        direct_sorted = [(ik, e) for ik, e in entries if not e.get("is_repaired", False)]
        repaired_sorted = [(ik, e) for ik, e in entries if e.get("is_repaired", False)]
        prom_thresh = float(getattr(cfg, "repair_promote_thresh", 0.30))
        if prom_thresh > 0.0:
            direct_6m = []
            seen_d6 = set()
            for tol in (0.0025, 0.0060):
                for ik, e in direct_sorted:
                    if ik not in seen_d6 and abs(e["mass"] - neutral_mass) <= tol:
                        seen_d6.add(ik)
                        direct_6m.append((ik, e))
            n_rep_slots = max(4 if (use_c2ms and cycle_prom_margin < 9.0) else 0, max_candidates - len(direct_6m))
            if use_foam:
                best_dir_tf_p = max((float(e_d.get("tf_prob_mean", 0.0)) for _, e_d in direct_6m), default=0.0)
                block_foam_r1 = best_dir_tf_p > foam_r1_dir_p
                top_rep = []
                foam_used = 0
                for ik, e in repaired_sorted:
                    if len(top_rep) >= n_rep_slots:
                        break
                    if abs(e["mass"] - neutral_mass) <= 0.0050 and ik not in seen_d6:
                        is_f = bool(e.get("from_foam", False))
                        if is_f and foam_used >= foam_max_k:
                            continue
                        if is_f:
                            foam_used += 1
                        top_rep.append((ik, e))
                unblocked_rep = [(ik, e) for ik, e in top_rep if not (block_foam_r1 and e.get("from_foam", False))]
            else:
                top_rep = [
                    (ik, e) for ik, e in repaired_sorted
                    if abs(e["mass"] - neutral_mass) <= 0.0050 and ik not in seen_d6
                ][:n_rep_slots]
                unblocked_rep = top_rep
            best_rep_ev = max((_cycle_ev(e) for _, e in unblocked_rep), default=-1e9)
            best_rep_sc = max((_score_scalar(e, ik) for ik, e in unblocked_rep), default=-1e9)
            for idx_d, (ik, e) in enumerate(direct_6m):
                if use_c2ms and cycle_prom_margin < 9.0 and unblocked_rep:
                    if best_rep_sc > _score_scalar(e, ik) and best_rep_ev >= _cycle_ev(e) + cycle_prom_margin:
                        break
                if idx_d < 1 or float(e["votes"]) > prom_thresh or float(e.get("tf_prob_mean", 0.0)) >= 0.008:
                    push(e["smiles"], ik, "model_direct_conf")
                else:
                    break
            tail_direct = [(ik, e) for ik, e in direct_6m if ik not in seen]
            rem_rep = [(ik, e) for ik, e in top_rep if ik not in seen]
            rem_pool = tail_direct + rem_rep
            rem_pool.sort(key=_score_entry)
            for ik, e in rem_pool:
                push(e["smiles"], ik, "model_repaired_5mDa" if e.get("is_repaired", False) else "model_direct_tail")
        else:
            for tol in (0.0025, 0.0060):
                for ik, e in direct_sorted:
                    if abs(e["mass"] - neutral_mass) <= tol:
                        push(e["smiles"], ik, f"model_{int(round(tol * 1000))}mDa")
            for ik, e in repaired_sorted:
                if abs(e["mass"] - neutral_mass) <= 0.0050:
                    push(e["smiles"], ik, "model_repaired_5mDa")
        for tol in (0.0150, cfg.mass_tol_da):
            for ik, e in direct_sorted:
                if abs(e["mass"] - neutral_mass) <= tol:
                    push(e["smiles"], ik, f"model_{int(round(tol * 1000))}mDa")
        for ik, e in direct_sorted:
            push(e["smiles"], ik, "model_off_mass")
        for ik, e in repaired_sorted:
            push(e["smiles"], ik, "model_repaired_fallback")
        return ranked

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
    pools: Optional[Dict[Any, Dict[str, dict]]] = None,
    policy_idx: int = 0,
):
    gen_model.eval()
    if pools is None:
        pools = {}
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
                            "pol_votes": {policy_idx: 1.0},
                            "pol_lp_sum": {policy_idx: lp_val},
                            "pol_best_lp": {policy_idx: lp_val},
                            "pol_lps": {policy_idx: [lp_val]},
                        }
                    else:
                        ent["votes"] += 1
                        ent["lp"] += lp_val
                        ent["lps"].append(lp_val)
                        if lp_val > ent["best_lp"]:
                            ent["best_lp"] = lp_val
                            ent["smiles"] = smi
                        pv = ent.setdefault("pol_votes", {})
                        pv[policy_idx] = pv.get(policy_idx, 0.0) + 1.0
                        plp = ent.setdefault("pol_lp_sum", {})
                        plp[policy_idx] = plp.get(policy_idx, 0.0) + lp_val
                        pbl = ent.setdefault("pol_best_lp", {})
                        if lp_val > pbl.get(policy_idx, -1e9):
                            pbl[policy_idx] = lp_val
                        ent.setdefault("pol_lps", {}).setdefault(policy_idx, []).append(lp_val)
                row += 1

            if (b_idx + 1) % log_every == 0 or (b_idx + 1) == len(loader):
                log(f"  gen batch [{b_idx + 1:4d}/{len(loader):4d}] (pol={policy_idx}) | validity {100.0 * n_valid / max(n_sampled, 1):5.1f}% | {time.time() - t0:6.1f}s")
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
    if cfg.epochs == 0 and not cfg.use_rlvr_grpo and not cfg.use_stage3_synth_ms2:
        smi_variants = {
            smi: [[smiles_tokenizer.token_to_id.get(t, smiles_tokenizer.unk_idx) for t in smiles_tokenizer.tokenize(smi)]]
            for smi in pd.unique(smiles_arr[val_idx]).tolist()
        }
    else:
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

    homog_partner_map: Optional[Dict[int, tuple]] = None
    if cfg.epochs > 0 and cfg.sft_homog_multi_ce_prob > 0.0:
        _h_grps: Dict[Tuple[str, int, int], List[int]] = {}
        for _r in train_idx:
            _ri = int(_r)
            _ik = str(key_arr[_ri])
            _im = int(round(float(train_features_mmap[_ri, 0])))
            _pm = int(round(float(train_features_mmap[_ri, 1]) * 5.0))
            _lst = _h_grps.setdefault((_ik, _im, _pm), [])
            if len(_lst) < 8:
                _lst.append(_ri)
        homog_partner_map = {}
        for _grp_rows in _h_grps.values():
            if len(_grp_rows) >= 2:
                for _ri in _grp_rows:
                    homog_partner_map[_ri] = tuple(x for x in _grp_rows if x != _ri)
        log(f"[{name}] indexed {len(homog_partner_map):,} train spectra with homogeneous-adduct multi-CE partners "
            f"(p={cfg.sft_homog_multi_ce_prob:.2f}, marlin_drop_p={cfg.sft_marlin_peak_dropout_p:.2f})")

    ds_common = dict(
        features=train_features_mmap, offsets=train_offsets, lengths=train_lengths,
        mzs=train_mzs, ints=train_ints, smiles_arr=smiles_arr,
        max_peaks=cfg.max_peaks, min_peak_rel_int=cfg.min_peak_rel_int, min_keep_peaks=cfg.min_keep_peaks,
        feature_idx=cfg.feature_idx, scaler=feature_scaler,
        smi_variants=smi_variants, bos_idx=smiles_tokenizer.bos_idx, eos_idx=smiles_tokenizer.eos_idx,
        ce_override=train_ce_resolved,
    )
    train_dataset = MassSpecDataset(
        indices=train_fit_idx,
        augment_p=cfg.smiles_augment_p,
        homog_partner_map=homog_partner_map,
        homog_multi_ce_prob=cfg.sft_homog_multi_ce_prob,
        sft_marlin_peak_dropout_p=cfg.sft_marlin_peak_dropout_p,
        **ds_common,
    )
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
            train_dataset.scaler = feature_scaler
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
        req_fnames = [cfg.init_s2s_filename]
        if cfg.use_dual_policy and cfg.aux_s2s_filename not in req_fnames:
            req_fnames.append(cfg.aux_s2s_filename)
        if cfg.use_tri_policy:
            for af in cfg.aux_s2s_filenames:
                if af not in req_fnames:
                    req_fnames.append(af)
        for fname in req_fnames:
            fpath = s2s_init_dir / fname
            if not fpath.exists():
                log(f"[{name}] downloading {fname} from Kaggle dataset {cfg.init_s2s_dataset} -> {s2s_init_dir} ...")
                subprocess.run(
                    ["kaggle", "datasets", "download", "-d", cfg.init_s2s_dataset, "-f", fname, "-p", str(s2s_init_dir), "--unzip", "--force"],
                    check=True,
                )
        s2s_init_pt = s2s_init_dir / cfg.init_s2s_filename
        init_ckpt = torch.load(s2s_init_pt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(init_ckpt["state_dict"], strict=False)
        if cfg.epochs == 0 and "scaler" in init_ckpt:
            sc_d = init_ckpt["scaler"]
            feature_scaler = RobustFeatureScaler(sc_d["median"], sc_d["scale"], sc_d.get("clip", cfg.robust_clip))
            train_dataset.scaler = feature_scaler
            val_dataset.scaler = feature_scaler
            with torch.no_grad():
                raw_model.feat_median.copy_(torch.from_numpy(feature_scaler.median).to(device))
                raw_model.feat_scale.copy_(torch.from_numpy(feature_scaler.scale).to(device))
        else:
            with torch.no_grad():
                raw_model.feat_median.copy_(torch.from_numpy(feature_scaler.median).to(device))
                raw_model.feat_scale.copy_(torch.from_numpy(feature_scaler.scale).to(device))
        log(f"[{name}] initialized full SpectralSmilesTransformer from {cfg.init_s2s_dataset}/{cfg.init_s2s_filename}!")

    if cfg.interp_ckpt_path and cfg.interp_alpha > 0.0:
        interp_pt = _ensure_fpnet_dataset_file(cfg.interp_ckpt_path)
        assert interp_pt is not None and interp_pt.exists(), f"[{name}] interp_ckpt_path {cfg.interp_ckpt_path!r} not found!"
        alpha = float(cfg.interp_alpha)
        other_ckpt = torch.load(interp_pt, map_location="cpu", weights_only=False)
        other_sd = other_ckpt["state_dict"]
        n_interp = 0
        with torch.no_grad():
            for k, p in raw_model.named_parameters():
                if k in other_sd and p.shape == other_sd[k].shape and p.is_floating_point():
                    p.copy_((1.0 - alpha) * p.detach().cpu() + alpha * other_sd[k].float())
                    n_interp += 1
        assert n_interp > 0, f"[{name}] 0 parameters matched when interpolating {interp_pt}!"
        log(f"[{name}] interpolated {n_interp} tensors with {interp_pt} (alpha={alpha:.2f})!")

    total_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    log(f"[{name}] total trainable parameters: {total_params:,}")

    _lm_lr = cfg.lr * (cfg.lm_lr_mult if LM_CKPT is not None else 1.0)
    _gate_lr = cfg.lr * cfg.gate_lr_mult
    _new_decay, _new_nodecay, _gate_params, _lm_decay, _lm_nodecay = [], [], [], [], []
    for n, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith((".x_gate", ".edge_val_gate")) or n in ("layer_pair_scale", "int_key_scale"):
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

    grad_accum = max(1, int(getattr(cfg, "grad_accum_steps", 1)))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / float(grad_accum)))
    total_steps = max(1, steps_per_epoch * cfg.epochs)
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
    log(f"[{name}] schedule: total_steps={total_steps:,} (grad_accum={grad_accum}, eff_bs={cfg.batch_size * grad_accum}), "
        f"warmup_steps={warmup_steps:,}, freeze_lm_steps={freeze_lm_steps:,}, "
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
            "encoder_arch": raw_model.encoder_arch,
            "d_edge": raw_model.d_edge,
            "n_tri_peaks": raw_model.n_tri_peaks,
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
        accum_cnt = 0
        opt_ep_step = 0
        lm_active = (global_step >= freeze_lm_steps)
        for p in _lm_all_params:
            if p.requires_grad != lm_active:
                p.requires_grad_(lm_active)
        optimizer.zero_grad(set_to_none=True)
        t_ep = time.time()

        for step, batch in enumerate(train_loader):
            is_last_micro = ((step + 1) == len(train_loader))
            if accum_cnt == 0:
                lm_active = (global_step >= freeze_lm_steps)
                for p in _lm_all_params:
                    if p.requires_grad != lm_active:
                        p.requires_grad_(lm_active)
                cur_accum_target = min(grad_accum, len(train_loader) - step)

            features = batch["features"].to(device, non_blocking=True)
            mzs = batch["mzs"].to(device, non_blocking=True)
            ints = batch["intensities"].to(device, non_blocking=True)
            lengths = batch["lengths"].to(device, non_blocking=True)
            dec_in = batch["decoder_input_ids"].to(device, non_blocking=True)
            targets = batch["target_ids"].to(device, non_blocking=True)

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
                log(f"[{name}] WARNING: skipping Ep {epoch} micro-step {step + 1} with anomalous loss={float(loss.item()):.4f} (consec={consec_spikes})")
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0
                if consec_spikes >= 3:
                    log(f"[{name}] ROLLBACK: restoring last_good_state and clearing AdamW moments after 3 consecutive high-loss batches")
                    raw_model.load_state_dict(last_good_state)
                    optimizer.state.clear()
                    consec_spikes = 0
                continue

            consec_spikes = 0
            loss_val = float(loss.item())
            scaler.scale(loss / float(max(1, cur_accum_target))).backward()
            accum_cnt += 1
            running_train_loss += loss_val
            n_valid_steps += 1

            if accum_cnt < cur_accum_target and not is_last_micro:
                continue

            scaler.unscale_(optimizer)
            if accum_cnt < cur_accum_target and accum_cnt > 0:
                rescale = float(cur_accum_target) / float(accum_cnt)
                for p in raw_model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(rescale)

            global_step += 1
            opt_ep_step += 1
            accum_cnt = 0

            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in raw_model.parameters() if p.requires_grad],
                max_norm=cfg.max_grad_norm,
            )
            if not torch.isfinite(grad_norm):
                log(f"[{name}] WARNING: skipping Ep {epoch} opt-step {opt_ep_step} with non-finite grad_norm")
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                scheduler.step()
                continue

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            with torch.no_grad():
                for b_blk in raw_model.smiles_decoder.blocks:
                    b_blk.x_gate.clamp_(min=-2.0, max=2.0)
                for e_blk in raw_model.encoder_layers:
                    if hasattr(e_blk, "edge_val_gate"):
                        e_blk.edge_val_gate.clamp_(min=-2.0, max=2.0)

            if opt_ep_step % cfg.log_interval == 0 or is_last_micro:
                avg_loss = running_train_loss / max(1, n_valid_steps)
                if loss_val < 0.70:
                    last_good_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                ppl = math.exp(min(avg_loss, 20.0))
                cur_lr = optimizer.param_groups[0]["lr"]
                lm_lr_cur = optimizer.param_groups[3]["lr"] if lm_active else 0.0
                x_gates = [float(torch.tanh(b.x_gate).item()) for b in raw_model.smiles_decoder.blocks]
                g_mean = sum(abs(g) for g in x_gates) / max(len(x_gates), 1)
                log(f"[{name}] Ep {epoch:2d}/{cfg.epochs} | Step [{opt_ep_step:4d}/{steps_per_epoch:4d}] | "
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

    HELD_OUT_KEYS_S3 = frozenset(val_novel_keys) | frozenset(val_np_keys) | frozenset(key_arr[val_seen_idx])
    if cfg.use_stage3_synth_ms2 and cfg.synth_sft_steps > 0:
        s3_ema_state, s3_hist = train_stage3_synth_ms2(
            raw_model, LM_CKPT, train_dataset, train_idx, lib_arr, key_arr, smiles_arr,
            HELD_OUT_KEYS_S3, smiles_tokenizer, feature_scaler, cfg, device, amp_dtype, name,
        )
        best_state = s3_ema_state
        history.extend(s3_hist)
        json.dump(history, open(out_dir / "progress.json", "w"), indent=2)

    if cfg.use_encoder_unfreeze_sft and cfg.unfreeze_steps > 0:
        u_ema_state, u_hist = train_merged_spec_encoder_unfreeze(
            raw_model, train_dataset, train_idx, lib_arr, key_arr, smiles_arr,
            smiles_tokenizer, feature_scaler, cfg, device, amp_dtype, name,
        )
        best_state = u_ema_state
        history.extend(u_hist)
        json.dump(history, open(out_dir / "progress.json", "w"), indent=2)
        if bool(run_spec.get("save_ckpt", True)):
            _save_ckpt(best_state)

    fp_base_model = raw_model
    if cfg.use_rlvr_grpo and cfg.rlvr_steps > 0:
        if int(getattr(cfg, "rlvr_unfreeze_top_enc_layers", 0)) > 0 and cfg.use_substructure_fp_reranker:
            fp_base_model = copy.deepcopy(raw_model).to(device).eval()
            for p_fpb in fp_base_model.parameters():
                p_fpb.requires_grad_(False)
        grpo_ema_state, rl_hist = train_rlvr_grpo(
            raw_model, train_dataset, train_idx, lib_arr, key_arr, smiles_arr,
            smiles_tokenizer, cfg, device, amp_dtype, name,
        )
        best_state = grpo_ema_state
        history.extend(rl_hist)
        json.dump(history, open(out_dir / "progress.json", "w"), indent=2)
        if bool(run_spec.get("save_ckpt", True)):
            _save_ckpt(best_state)

    if cfg.use_tri_policy and cfg.init_s2s_dataset:
        slug_safe = cfg.init_s2s_dataset.replace("/", "__")
        s2s_init_dir = Path("/content/ws/s2s_init") / slug_safe
        aux_decs: List[SmilesDecoder] = []
        for af in cfg.aux_s2s_filenames:
            aux_pt = s2s_init_dir / af
            if aux_pt.exists():
                aux_ckpt = torch.load(aux_pt, map_location="cpu", weights_only=False)
                aux_sd = {
                    k[len("smiles_decoder."):]: v
                    for k, v in aux_ckpt["state_dict"].items()
                    if k.startswith("smiles_decoder.")
                }
                aux_dec = copy.deepcopy(raw_model.smiles_decoder).to(device).eval()
                aux_dec.load_state_dict(aux_sd, strict=True)
                for p in aux_dec.parameters():
                    p.requires_grad_(False)
                aux_decs.append(aux_dec)
                log(f"[{name}] loaded Tri-Policy auxiliary decoder #{len(aux_decs)}: {aux_pt.name}")
            else:
                log(f"[{name}] WARNING: Tri-Policy aux file {aux_pt} not found!")
        raw_model.set_aux_decoders(aux_decs)
        raw_model.use_tri_policy_mode = True
        raw_model.active_decoder_idx = 0
        log(f"[{name}] enabled Full-Budget Tri-Policy Mode with {1 + len(aux_decs)} decoders (weights={cfg.tri_policy_weights}, agree_bonus={cfg.pol_agree_bonus})!")
    elif cfg.use_dual_policy and cfg.init_s2s_dataset:
        slug_safe = cfg.init_s2s_dataset.replace("/", "__")
        aux_pt = Path("/content/ws/s2s_init") / slug_safe / cfg.aux_s2s_filename
        if aux_pt.exists():
            aux_ckpt = torch.load(aux_pt, map_location="cpu", weights_only=False)
            aux_sd = {
                k[len("smiles_decoder."):]: v
                for k, v in aux_ckpt["state_dict"].items()
                if k.startswith("smiles_decoder.")
            }
            aux_dec = copy.deepcopy(raw_model.smiles_decoder).to(device).eval()
            aux_dec.load_state_dict(aux_sd, strict=True)
            for p in aux_dec.parameters():
                p.requires_grad_(False)
            raw_model.set_aux_decoder(aux_dec)
            raw_model.dual_policy_alpha = float(cfg.dual_policy_alpha)
            log(f"[{name}] enabled Shared-Encoder Dual-Policy with auxiliary decoder {aux_pt.name} (alpha={cfg.dual_policy_alpha:.2f})!")
        else:
            log(f"[{name}] WARNING: aux_s2s_filename {aux_pt} not found; running single policy.")

    # 7b. Train or Load Neural Substructure Fingerprint Head (Todo 2: exp13_neural_substructure_fp_head) if enabled
    fp_net: Optional[SpectralSubstructureFPNet] = None
    if cfg.use_substructure_fp_reranker:
        fp_init = Path(cfg.init_fpnet_path) if cfg.init_fpnet_path else None
        if fp_init is not None and not fp_init.exists():
            try:
                fp_dl_dir = Path("/content/ws/s2s_init/fpnet")
                fp_dl_dir.mkdir(parents=True, exist_ok=True)
                if not (fp_dl_dir / "substructure_fpnet.pt").exists():
                    subprocess.run(
                        ["kaggle", "datasets", "download", "-d", "johnnyhyland/casmi-2026-substructure-fpnet", "-f", "substructure_fpnet.pt", "-p", str(fp_dl_dir), "--unzip", "--force"],
                        check=True,
                    )
                if (fp_dl_dir / "substructure_fpnet.pt").exists():
                    fp_init = fp_dl_dir / "substructure_fpnet.pt"
            except Exception as e_fpdl:
                log(f"[{name}] warn: could not download johnnyhyland/casmi-2026-substructure-fpnet: {e_fpdl!r}")
        if fp_init is not None and fp_init.exists():
            t_fpl = time.time()
            fp_ckpt = torch.load(fp_init, map_location="cpu", weights_only=False)
            if getattr(fp_base_model, "encoder_arch", "pairwise_v1") != "pairwise_v1":
                b1_dl_dir = Path("/content/ws/s2s_init/johnnyhyland__casmi-2026-spec2smiles-model")
                b1_pt = b1_dl_dir / "spec2smiles_model.pt"
                if not b1_pt.exists():
                    _repo_root = Path(__file__).resolve().parent.parent
                    for cand_b1 in (
                        _repo_root / "results" / "kaggle_s2s_dataset" / "spec2smiles_model.pt",
                        _repo_root / "results" / "kaggle_spec2smiles_model" / "spec2smiles_model.pt",
                        _repo_root / "results" / "plan_s2s_full" / "full_180_np_6ep" / "spec2smiles_model.pt",
                    ):
                        if cand_b1.exists():
                            b1_pt = cand_b1
                            break
                if not b1_pt.exists():
                    b1_dl_dir.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        [
                            "kaggle", "datasets", "download",
                            "-d", "johnnyhyland/casmi-2026-spec2smiles-model",
                            "-f", "spec2smiles_model.pt",
                            "-p", str(b1_dl_dir), "--unzip", "--force",
                        ],
                        check=True,
                    )
                    b1_pt = b1_dl_dir / "spec2smiles_model.pt"
                b1_ckpt = torch.load(b1_pt, map_location="cpu", weights_only=False)
                b1_mcfg = dict(b1_ckpt.get("model_config") or {})
                fp_b1_cfg = copy.deepcopy(cfg)
                fp_b1_cfg.encoder_arch = str(b1_mcfg.get("encoder_arch", "pairwise_v1"))
                fp_b1_cfg.num_encoder_layers = int(b1_mcfg.get("num_encoder_layers", 6))
                fp_b1_cfg.use_phys_obs_encoder = bool(b1_mcfg.get("use_phys_obs_encoder", False))
                fp_b1_cfg.use_formula_aux_head = bool(b1_mcfg.get("use_formula_aux_head", False))
                fp_base_model = SpectralSmilesTransformer(
                    vocab_size=len(smiles_tokenizer),
                    cfg=fp_b1_cfg,
                    pad_idx=smiles_tokenizer.pad_idx,
                    bos_idx=smiles_tokenizer.bos_idx,
                    eos_idx=smiles_tokenizer.eos_idx,
                )
                fp_base_model.load_state_dict(b1_ckpt["state_dict"], strict=False)
                with torch.no_grad():
                    fp_base_model.feat_median.copy_(torch.from_numpy(feature_scaler.median))
                    fp_base_model.feat_scale.copy_(torch.from_numpy(feature_scaler.scale))
                fp_base_model.to(device).eval()
                for p_b1f in fp_base_model.parameters():
                    p_b1f.requires_grad_(False)
                log(f"[{name}] instantiated pairwise_v1 fp_base_model from {b1_pt} for SpectralSubstructureFPNet compatibility")
            fp_net = SpectralSubstructureFPNet(
                base_model=fp_base_model,
                active_bit_idx=fp_ckpt["active_bit_idx"],
                prior_logits=fp_ckpt["prior_logits"],
                pos_weights=fp_ckpt["pos_weights"],
                hidden_dim=1536,
                n_queries=4,
                dropout=0.0,
            )
            fp_sd = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in fp_ckpt["state_dict"].items()}
            fp_net.load_state_dict(fp_sd, strict=False)
            fp_net.to(device).eval()
            log(f"[{name}] loaded pretrained SpectralSubstructureFPNet ({len(fp_net.active_bit_idx):,} active bits) from {fp_init} in {time.time() - t_fpl:.1f}s")
        else:
            full_train_idx = np.sort(np.setdiff1d(pool_idx[~_held[pool_idx]], val_seen_idx))
            assert not (set(key_arr[full_train_idx]) & (val_np_keys | val_novel_keys)), "held-out molecules leaked into fp_net train"
            fp_net = train_substructure_fp_net(
                raw_model=raw_model,
                full_train_idx=full_train_idx,
                val_eval_rows=eval_novel_rows,
                lib_arr=lib_arr,
                train_features_mmap=train_features_mmap,
                train_offsets=train_offsets,
                train_lengths=train_lengths,
                train_mzs=train_mzs,
                train_ints=train_ints,
                smiles_arr=smiles_arr,
                key_arr=key_arr,
                feature_scaler=feature_scaler,
                train_ce_resolved=train_ce_resolved,
                data_dir=data_dir,
                out_dir=out_dir,
                cfg=cfg,
                device=device,
                amp_dtype=amp_dtype,
            )

    c2ms_eval_net = None
    _c2ms_eval_graph_cache: Dict[str, Any] = {}
    _score_c2ms_fn = None
    if bool(getattr(cfg, "use_c2ms_reranker", False)):
        c2_p = _ensure_fpnet_dataset_file(getattr(cfg, "init_c2ms_path", None))
        if c2_p is not None and c2_p.exists():
            from lm.c2ms_linegraph import load_c2ms_checkpoint as _load_c2ms_ev, score_pools_with_c2ms as _score_c2ms_fn
            t_c2l = time.time()
            c2ms_eval_net = _load_c2ms_ev(c2_p, device)
            c2ms_eval_net.eval()
            log(f"[{name}] loaded pretrained DualLineGraphC2MSNet from {c2_p} in {time.time() - t_c2l:.1f}s")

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
        if cfg.epochs == 0 and (cfg.init_ckpt_path or cfg.init_s2s_dataset) and not cfg.interp_ckpt_path:
            pool_cache_dir = out_dir.parent / "_pool_cache"
            pool_cache_dir.mkdir(parents=True, exist_ok=True)
            if cfg.use_tri_policy and not cfg.use_rlvr_grpo and not cfg.use_stage3_synth_ms2:
                ckpt_tag = "tri_policy_v5_v6_v4"
            elif cfg.use_rlvr_grpo or cfg.use_dual_policy or cfg.use_stage3_synth_ms2 or cfg.init_s2s_filename != "spec2smiles_model.pt":
                ckpt_tag = name
            elif cfg.init_ckpt_path:
                ckpt_tag = Path(cfg.init_ckpt_path).parent.name
            else:
                ckpt_tag = cfg.init_s2s_dataset.replace("/", "__")
            stage_cache_file = pool_cache_dir / (
                f"{ckpt_tag}_{set_name}_n{len(mols)}_s{cfg.num_samples_eval}"
                f"_mt{int(cfg.use_multi_temp_schedule)}_cd{int(cfg.use_consensus_decoding)}x{cfg.num_consensus_samples}"
                f"_tf{int(cfg.use_teacher_forced_rescoring)}k{cfg.tf_rescore_top_k}_seed{cfg.seed}.pkl"
            )
        if stage_cache_file is not None and stage_cache_file.exists():
            pools, n_s, n_v = copy.deepcopy(pickle.load(open(stage_cache_file, "rb")))
            log(f"  [{set_name:9s}] loaded cached stage pools ({stage_cache_file.name}) in {time.time() - t0:.2f}s")
        else:
            raw_model.active_decoder_idx = 0
            torch.manual_seed(cfg.seed)
            pools, n_s, n_v = generate_candidate_pools(raw_model, loader, row_mols, cfg.num_samples_eval, smiles_tokenizer, cfg, device, amp_dtype, policy_idx=0)
            if cfg.use_consensus_decoding:
                t_c = time.time()
                n_cs, n_cnew = augment_pools_with_consensus(raw_model, eval_ds, row_mols, pools, smiles_tokenizer, cfg, device, amp_dtype, policy_idx=0)
                log(f"  [{set_name:9s}] consensus decoding (pol=0): {n_cs} sampled, {n_cnew} new unique candidates added in {time.time() - t_c:.1f}s")
            if bool(getattr(raw_model, "use_tri_policy_mode", False)):
                for p_aux_i in range(1, 1 + len(raw_model._aux_decoder_list)):
                    raw_model.active_decoder_idx = p_aux_i
                    torch.manual_seed(cfg.seed)
                    n_s_aux = cfg.aux_num_samples_eval[p_aux_i - 1] if p_aux_i - 1 < len(cfg.aux_num_samples_eval) else cfg.num_samples_eval
                    _, ns_a, nv_a = generate_candidate_pools(
                        raw_model, loader, row_mols, n_s_aux, smiles_tokenizer, cfg, device, amp_dtype, pools=pools, policy_idx=p_aux_i
                    )
                    n_s += ns_a
                    n_v += nv_a
                    if cfg.use_consensus_decoding:
                        t_ca = time.time()
                        n_c_aux = cfg.aux_consensus_samples[p_aux_i - 1] if p_aux_i - 1 < len(cfg.aux_consensus_samples) else cfg.num_consensus_samples
                        n_cs_a, n_cnew_a = augment_pools_with_consensus(
                            raw_model, eval_ds, row_mols, pools, smiles_tokenizer, cfg, device, amp_dtype,
                            policy_idx=p_aux_i, num_samples_override=n_c_aux,
                        )
                        log(f"  [{set_name:9s}] consensus decoding (pol={p_aux_i}): {n_cs_a} sampled, {n_cnew_a} new unique candidates added in {time.time() - t_ca:.1f}s")
                raw_model.active_decoder_idx = 0
            if cfg.use_teacher_forced_rescoring:
                t_tf = time.time()
                n_tfr = rescore_pools_teacher_forced(raw_model, eval_ds, row_mols, pools, neutral, smiles_tokenizer, cfg, device, amp_dtype)
                log(f"  [{set_name:9s}] teacher-forced rescoring: rescored {n_tfr} candidates across multi-spectra in {time.time() - t_tf:.1f}s")
            if stage_cache_file is not None:
                try:
                    pickle.dump((copy.deepcopy(pools), n_s, n_v), open(stage_cache_file, "wb"))
                except Exception:
                    pass
        if bool(getattr(cfg, "use_merged_spec_s2s", False)):
            t_ms = time.time()
            for _, p_dict in pools.items():
                for _, e in p_dict.items():
                    e["orig_pol_votes"] = dict(e.get("pol_votes", {}))
                    e["orig_pol_lp_sum"] = dict(e.get("pol_lp_sum", {}))
                    e["orig_pol_best_lp"] = dict(e.get("pol_best_lp", {}))
                    if "pol_tf_prob" in e:
                        e["orig_pol_tf_prob"] = dict(e["pol_tf_prob"])
                        e["orig_pol_tf_mean_lp"] = dict(e.get("pol_tf_mean_lp", {}))
                        e["orig_pol_tf_max_lp"] = dict(e.get("pol_tf_max_lp", {}))
            raw_model.active_decoder_idx = 0
            torch.manual_seed(cfg.seed + 404)
            n_ms0, n_mnew0 = augment_pools_with_merged_spectrum(
                raw_model, eval_ds, row_mols, pools, smiles_tokenizer, cfg, device, amp_dtype, policy_idx=0
            )
            n_ms_tot, n_mnew_tot = n_ms0, n_mnew0
            if bool(getattr(raw_model, "use_tri_policy_mode", False)):
                for p_aux_i in range(1, 1 + len(raw_model._aux_decoder_list)):
                    raw_model.active_decoder_idx = p_aux_i
                    torch.manual_seed(cfg.seed + 404)
                    n_m_aux = (
                        cfg.aux_merged_spec_samples[p_aux_i - 1]
                        if p_aux_i - 1 < len(cfg.aux_merged_spec_samples)
                        else cfg.merged_spec_samples_eval
                    )
                    nms_a, nmnew_a = augment_pools_with_merged_spectrum(
                        raw_model, eval_ds, row_mols, pools, smiles_tokenizer, cfg, device, amp_dtype,
                        policy_idx=p_aux_i, num_samples_override=n_m_aux,
                    )
                    n_ms_tot += nms_a
                    n_mnew_tot += nmnew_a
                raw_model.active_decoder_idx = 0
            n_tfr_ms = rescore_pools_teacher_forced(
                raw_model, eval_ds, row_mols, pools, neutral, smiles_tokenizer, cfg, device, amp_dtype,
                include_merged=True,
            )
            for _, p_dict in pools.items():
                for _, e in p_dict.items():
                    if "pol_tf_prob" in e:
                        e["mer_pol_tf_prob"] = dict(e["pol_tf_prob"])
                        e["mer_pol_tf_mean_lp"] = dict(e.get("pol_tf_mean_lp", {}))
                        e["mer_pol_tf_max_lp"] = dict(e.get("pol_tf_max_lp", {}))
                    if "orig_pol_tf_prob" in e and "mer_pol_tf_prob" in e:
                        for p_k in list(e["mer_pol_tf_prob"].keys()):
                            if p_k in e["orig_pol_tf_prob"]:
                                p_blend = 0.65 * e["orig_pol_tf_prob"][p_k] + 0.35 * e["mer_pol_tf_prob"][p_k]
                                mlp_blend = 0.65 * e["orig_pol_tf_mean_lp"][p_k] + 0.35 * e["mer_pol_tf_mean_lp"][p_k]
                                xlp_blend = max(e["orig_pol_tf_max_lp"][p_k], e["mer_pol_tf_max_lp"][p_k])
                                e["pol_tf_prob"][p_k] = p_blend
                                e["pol_tf_mean_lp"][p_k] = mlp_blend
                                e["pol_tf_max_lp"][p_k] = xlp_blend
                                e["pol_tf_geom"][p_k] = math.exp(max(min(mlp_blend, 0.0), -30.0))
            log(f"  [{set_name:9s}] merged-spectrum S2S: {n_ms_tot} sampled ({n_mnew_tot} new unique cands), {n_tfr_ms} TF-rescored in {time.time() - t_ms:.1f}s")
        if bool(getattr(raw_model, "use_tri_policy_mode", False)):
            apply_tri_policy_blend(pools, cfg.tri_policy_weights, cfg.pol_agree_bonus)
        if cfg.use_mbr_lm_reranker:
            t_mbr = time.time()
            n_mbr = score_pools_mbr_and_lm(
                pools, neutral, smiles_tokenizer, cfg, device,
                lm_prior_model=None, fallback_decoder=raw_model.smiles_decoder,
            )
            log(f"  [{set_name:9s}] MBR consensus + pretrained LM prior: scored {n_mbr} cands in {time.time() - t_mbr:.1f}s")
        if cfg.use_fragment_reranker:
            t_fr = time.time()
            n_frs = score_pools_fragments(
                pools, rows, row_mols, train_mzs, train_ints, train_offsets, train_lengths,
                train_features_mmap, adduct_arr, neutral, cfg,
            )
            log(f"  [{set_name:9s}] in-silico 2-bond fragment scorer: scored {n_frs} cands in {time.time() - t_fr:.1f}s")
        if cfg.use_substructure_fp_reranker and fp_net is not None:
            t_fp = time.time()
            n_fps = score_pools_substructure_fp(
                fp_net, pools, rows, row_mols, train_mzs, train_ints, train_offsets, train_lengths,
                train_features_mmap, feature_scaler, train_ce_resolved, neutral, cfg, device, amp_dtype,
            )
            log(f"  [{set_name:9s}] neural substructure FP scorer: scored {n_fps} cands in {time.time() - t_fp:.1f}s")
        if cfg.use_mass_delta_repair:
            t_rep = time.time()
            n_syn, n_tfr_rep = augment_and_score_repaired_pools(
                raw_model, fp_net, pools, rows, row_mols, train_mzs, train_ints, train_offsets, train_lengths,
                train_features_mmap, adduct_arr, feature_scaler, train_ce_resolved, neutral,
                smiles_tokenizer, cfg, device, amp_dtype,
            )
            log(f"  [{set_name:9s}] mass-delta & regio repair: synthesized {n_syn} on-5mDa cands ({n_tfr_rep} TF-rescored) in {time.time() - t_rep:.1f}s")

        spec_by_mol = {}
        for r, m in zip(rows, row_mols):
            a_i = int(train_offsets[r])
            b_i = a_i + int(train_lengths[r])
            spec_by_mol.setdefault(m, []).append({
                "mz": np.asarray(train_mzs[a_i:b_i], dtype=np.float32),
                "it": np.asarray(train_ints[a_i:b_i], dtype=np.float32),
                "prec": float(train_features_mmap[r, 1]),
                "ion_mode": float(train_features_mmap[r, 0]),
                "adduct": str(adduct_arr[r]) if adduct_arr is not None else "[M+H]+",
                "feat": np.asarray(train_features_mmap[r], dtype=np.float32),
                "ce_resolved": float(train_ce_resolved[r]) if train_ce_resolved is not None else float(train_features_mmap[r, 2]),
            })
        if bool(getattr(cfg, "use_c2ms_reranker", False)) and c2ms_eval_net is not None and _score_c2ms_fn is not None:
            t_c2s = time.time()
            _score_c2ms_fn(
                c2ms_eval_net, pools, spec_by_mol, device=device, batch_size=128,
                graph_cache=_c2ms_eval_graph_cache, neutral_by_mol=neutral,
            )
            log(f"  [{set_name:9s}] DualLineGraphC2MSNet forward simulator: scored pools in {time.time() - t_c2s:.1f}s")

        frag_ablation_res = {}
        if cfg.use_fragment_reranker:
            t_fa = time.time()
            orig_wf = cfg.frag_rerank_weight
            orig_fm = cfg.frag_mode
            orig_ufp = cfg.use_substructure_fp_reranker
            cfg.use_substructure_fp_reranker = False

            # Evaluate w_frag = 0.0 baseline first
            cfg.frag_rerank_weight = 0.0
            rr_0, h1_0, h25_0 = [], [], []
            for m in mols:
                rk_0 = rank_pool(pools.get(m, {}), neutral.get(m), frozenset(), cfg)
                hit_0 = next((i + 1 for i, (_, ik, _) in enumerate(rk_0) if ik == tkey[m]), None)
                rr_0.append(1.0 / hit_0 if hit_0 else 0.0)
                h1_0.append(hit_0 is not None and hit_0 <= 1)
                h25_0.append(hit_0 is not None and hit_0 <= 25)
            frag_ablation_res["none_w0.00"] = {
                "mrr": round(float(np.mean(rr_0)), 5),
                "hit1_pct": round(100.0 * float(np.mean(h1_0)), 2),
                "hit25_pct": round(100.0 * float(np.mean(h25_0)), 2),
            }

            modes_to_test = [
                ("v1", (0.15, 0.30, 0.40)),
                ("v2_all", (0.15, 0.25, 0.35, 0.50)),
                ("v2_sub", (0.15, 0.25, 0.35, 0.50)),
                ("v2_iso_gap", (0.15, 0.25, 0.35, 0.50)),
                ("v2_sub_gap", (0.15, 0.25, 0.35, 0.50)),
                ("v2_iso_z", (0.05, 0.10, 0.15, 0.25)),
                ("v2_hybrid", (0.15, 0.25, 0.35, 0.50)),
                ("v1_v2_hybrid", (0.15, 0.25, 0.35, 0.50)),
                ("v2_unc_gated", (0.75, 1.00, 1.25)),
            ]
            for fm, w_list in modes_to_test:
                apply_pool_frag_mode(pools, fm)
                for wf in w_list:
                    cfg.frag_rerank_weight = wf
                    rr_w, h1_w, h25_w = [], [], []
                    for m in mols:
                        rk_w = rank_pool(pools.get(m, {}), neutral.get(m), frozenset(), cfg)
                        hit_w = next((i + 1 for i, (_, ik, _) in enumerate(rk_w) if ik == tkey[m]), None)
                        rr_w.append(1.0 / hit_w if hit_w else 0.0)
                        h1_w.append(hit_w is not None and hit_w <= 1)
                        h25_w.append(hit_w is not None and hit_w <= 25)
                    frag_ablation_res[f"{fm}_w{wf:.2f}"] = {
                        "mrr": round(float(np.mean(rr_w)), 5),
                        "hit1_pct": round(100.0 * float(np.mean(h1_w)), 2),
                        "hit25_pct": round(100.0 * float(np.mean(h25_w)), 2),
                    }
            cfg.frag_rerank_weight = orig_wf
            cfg.frag_mode = orig_fm
            cfg.use_substructure_fp_reranker = orig_ufp
            apply_pool_frag_mode(pools, orig_fm)
            summary_keys = ["none_w0.00", "v1_w0.30", "v2_all_w0.35", "v2_sub_w0.35", "v2_iso_gap_w0.35", "v2_iso_z_w0.10", "v2_unc_gated_w1.00"]
            log(f"  [{set_name:9s}] Frag Physics Ablation ({time.time() - t_fa:.1f}s): " +
                " | ".join(f"{k}={frag_ablation_res[k]['mrr']:.4f} (H1={frag_ablation_res[k]['hit1_pct']:.1f}%)" for k in summary_keys if k in frag_ablation_res))

        fp_ablation_res = {}
        if cfg.use_substructure_fp_reranker and fp_net is not None:
            t_fpa = time.time()
            orig_wfp = cfg.fp_rerank_weight
            orig_fpm = cfg.fp_mode
            cfg.fp_rerank_weight = 0.0
            rr_0, h1_0, h25_0 = [], [], []
            for m in mols:
                rk_0 = rank_pool(pools.get(m, {}), neutral.get(m), frozenset(), cfg)
                hit_0 = next((i + 1 for i, (_, ik, _) in enumerate(rk_0) if ik == tkey[m]), None)
                rr_0.append(1.0 / hit_0 if hit_0 else 0.0)
                h1_0.append(hit_0 is not None and hit_0 <= 1)
                h25_0.append(hit_0 is not None and hit_0 <= 25)
            fp_ablation_res["exp12_base_w0.00"] = {
                "mrr": round(float(np.mean(rr_0)), 5),
                "hit1_pct": round(100.0 * float(np.mean(h1_0)), 2),
                "hit25_pct": round(100.0 * float(np.mean(h25_0)), 2),
            }
            fp_modes_to_test = [
                ("fp_raw", (0.10, 0.20, 0.30, 0.45, 0.60)),
                ("fp_pool_gap", (0.10, 0.20, 0.30, 0.45, 0.60)),
                ("fp_iso_gap", (0.10, 0.20, 0.30, 0.45, 0.60)),
                ("fp_iso_z", (0.04, 0.08, 0.12, 0.18, 0.25)),
                ("fp_hybrid", (0.10, 0.20, 0.30, 0.45, 0.60)),
                ("fp_unc_iso", (0.10, 0.20, 0.30, 0.45, 0.60)),
                ("fp_unc_gated", (0.10, 0.20, 0.30, 0.45, 0.60, 0.80)),
            ]
            for fpm, w_list in fp_modes_to_test:
                apply_pool_fp_mode(pools, fpm)
                for wfp in w_list:
                    cfg.fp_rerank_weight = wfp
                    rr_w, h1_w, h25_w = [], [], []
                    for m in mols:
                        rk_w = rank_pool(pools.get(m, {}), neutral.get(m), frozenset(), cfg)
                        hit_w = next((i + 1 for i, (_, ik, _) in enumerate(rk_w) if ik == tkey[m]), None)
                        rr_w.append(1.0 / hit_w if hit_w else 0.0)
                        h1_w.append(hit_w is not None and hit_w <= 1)
                        h25_w.append(hit_w is not None and hit_w <= 25)
                    fp_ablation_res[f"{fpm}_w{wfp:.2f}"] = {
                        "mrr": round(float(np.mean(rr_w)), 5),
                        "hit1_pct": round(100.0 * float(np.mean(h1_w)), 2),
                        "hit25_pct": round(100.0 * float(np.mean(h25_w)), 2),
                    }
            cfg.fp_rerank_weight = orig_wfp
            cfg.fp_mode = orig_fpm
            apply_pool_fp_mode(pools, orig_fpm)
            fp_sum_keys = [
                "exp12_base_w0.00", "fp_raw_w0.20", "fp_pool_gap_w0.20",
                "fp_iso_gap_w0.20", "fp_iso_z_w0.08", "fp_unc_iso_w0.20",
                "fp_unc_gated_w0.20", "fp_unc_gated_w0.30", "fp_unc_gated_w0.45",
            ]
            log(f"  [{set_name:9s}] Substructure FP Ablation ({time.time() - t_fpa:.1f}s): " +
                " | ".join(f"{k}={fp_ablation_res[k]['mrr']:.4f} (H1={fp_ablation_res[k]['hit1_pct']:.1f}%)" for k in fp_sum_keys if k in fp_ablation_res))

        repair_ablation_res = {}
        if cfg.use_mass_delta_repair:
            t_rpa = time.time()
            orig_ur = cfg.use_mass_delta_repair
            orig_sup = cfg.repair_sup_weight
            orig_pen = cfg.repair_penalty
            orig_prom = cfg.repair_promote_thresh

            # 1. Baseline without repair (exp13 exact)
            cfg.use_mass_delta_repair = False
            rr_0, h1_0, h25_0 = [], [], []
            for m in mols:
                rk_0 = rank_pool(pools.get(m, {}), neutral.get(m), frozenset(), cfg)
                hit_0 = next((i + 1 for i, (_, ik, _) in enumerate(rk_0) if ik == tkey[m]), None)
                rr_0.append(1.0 / hit_0 if hit_0 else 0.0)
                h1_0.append(hit_0 is not None and hit_0 <= 1)
                h25_0.append(hit_0 is not None and hit_0 <= 25)
            repair_ablation_res["exp13_base_no_repair"] = {
                "mrr": round(float(np.mean(rr_0)), 5),
                "hit1_pct": round(100.0 * float(np.mean(h1_0)), 2),
                "hit25_pct": round(100.0 * float(np.mean(h25_0)), 2),
            }

            cfg.use_mass_delta_repair = True
            rep_specs = [
                ("after_direct_sup0.00", 0.00, 0.25, 0.00),
                ("after_direct_sup0.02", 0.02, 0.25, 0.00),
                ("unified_prom_v0.30_p0.25", 0.02, 0.25, 0.30),
                ("unified_prom_v0.30_p0.15", 0.02, 0.15, 0.30),
                ("unified_prom_v0.65_p0.25", 0.02, 0.25, 0.65),
                ("unified_prom_v1.25_p0.25", 0.02, 0.25, 1.25),
            ]
            for r_name, sup_w, pen_w, prom_t in rep_specs:
                cfg.repair_sup_weight = sup_w
                cfg.repair_penalty = pen_w
                cfg.repair_promote_thresh = prom_t
                rr_w, h1_w, h25_w = [], [], []
                for m in mols:
                    rk_w = rank_pool(pools.get(m, {}), neutral.get(m), frozenset(), cfg)
                    hit_w = next((i + 1 for i, (_, ik, _) in enumerate(rk_w) if ik == tkey[m]), None)
                    rr_w.append(1.0 / hit_w if hit_w else 0.0)
                    h1_w.append(hit_w is not None and hit_w <= 1)
                    h25_w.append(hit_w is not None and hit_w <= 25)
                repair_ablation_res[r_name] = {
                    "mrr": round(float(np.mean(rr_w)), 5),
                    "hit1_pct": round(100.0 * float(np.mean(h1_w)), 2),
                    "hit25_pct": round(100.0 * float(np.mean(h25_w)), 2),
                }
            cfg.use_mass_delta_repair = orig_ur
            cfg.repair_sup_weight = orig_sup
            cfg.repair_penalty = orig_pen
            cfg.repair_promote_thresh = orig_prom
            log(f"  [{set_name:9s}] Mass-Delta & Regio Repair Ablation ({time.time() - t_rpa:.1f}s): " +
                " | ".join(f"{k}={v['mrr']:.4f} (H1={v['hit1_pct']:.1f}%, H25={v['hit25_pct']:.1f}%)" for k, v in repair_ablation_res.items()))

        merged_ablation_res = {}
        if bool(getattr(cfg, "use_merged_spec_s2s", False)):
            t_msa = time.time()
            mer_configs = [
                ("mer_off", 0.00, 0.00),
                ("mer_tf0.35", 0.00, 0.35),
                ("mer_v0.15_tf0.25", 0.15, 0.25),
                ("mer_v0.25_tf0.35", 0.25, 0.35),
                ("mer_v0.50_tf0.45", 0.50, 0.45),
            ]
            def _apply_mer_cfg(vw: float, bw: float):
                for _, p_dict in pools.items():
                    for _, e in p_dict.items():
                        if e.get("is_repaired", False):
                            continue
                        orig_pv = e.get("orig_pol_votes", {})
                        orig_plp = e.get("orig_pol_lp_sum", {})
                        mer_pv = e.get("mer_pol_votes", {})
                        mer_plp = e.get("mer_pol_lp_sum", {})
                        new_pv = {}
                        new_plp = {}
                        for p_k in set(orig_pv.keys()) | set(mer_pv.keys()):
                            v_val = float(orig_pv.get(p_k, 0.0)) + vw * float(mer_pv.get(p_k, 0.0))
                            lp_val = float(orig_plp.get(p_k, 0.0)) + vw * float(mer_plp.get(p_k, 0.0))
                            if v_val > 0.0:
                                new_pv[p_k] = v_val
                                new_plp[p_k] = lp_val
                        e["pol_votes"] = new_pv
                        e["pol_lp_sum"] = new_plp
                        if "orig_pol_tf_prob" in e and "mer_pol_tf_prob" in e:
                            for p_k in list(e["mer_pol_tf_prob"].keys()):
                                if p_k in e["orig_pol_tf_prob"]:
                                    p_bl = (1.0 - bw) * e["orig_pol_tf_prob"][p_k] + bw * e["mer_pol_tf_prob"][p_k]
                                    mlp_bl = (1.0 - bw) * e["orig_pol_tf_mean_lp"][p_k] + bw * e["mer_pol_tf_mean_lp"][p_k]
                                    xlp_bl = e["orig_pol_tf_max_lp"][p_k] if bw <= 0.0 else max(e["orig_pol_tf_max_lp"][p_k], e["mer_pol_tf_max_lp"][p_k])
                                    e["pol_tf_prob"][p_k] = p_bl
                                    e["pol_tf_mean_lp"][p_k] = mlp_bl
                                    e["pol_tf_max_lp"][p_k] = xlp_bl
                                    e["pol_tf_geom"][p_k] = math.exp(max(min(mlp_bl, 0.0), -30.0))
                if bool(getattr(raw_model, "use_tri_policy_mode", False)):
                    for _, p_dict in pools.items():
                        direct_only = {k: v for k, v in p_dict.items() if not v.get("is_repaired", False)}
                        apply_tri_policy_blend({"m": direct_only}, cfg.tri_policy_weights, cfg.pol_agree_bonus)

            for m_tag, vw, bw in mer_configs:
                _apply_mer_cfg(vw, bw)
                rr_m, h1_m, h25_m = [], [], []
                for m in mols:
                    p_eval = pools.get(m, {})
                    if vw <= 0.0:
                        p_eval = {k: v for k, v in p_eval.items() if not v.get("from_merged_spec", False)}
                    rk_m = rank_pool(p_eval, neutral.get(m), frozenset(), cfg)
                    hit_m = next((i + 1 for i, (_, ik, _) in enumerate(rk_m) if ik == tkey[m]), None)
                    rr_m.append(1.0 / hit_m if hit_m else 0.0)
                    h1_m.append(hit_m is not None and hit_m <= 1)
                    h25_m.append(hit_m is not None and hit_m <= 25)
                merged_ablation_res[m_tag] = {
                    "mrr": round(float(np.mean(rr_m)), 5),
                    "hit1_pct": round(100.0 * float(np.mean(h1_m)), 2),
                    "hit25_pct": round(100.0 * float(np.mean(h25_m)), 2),
                }
            _apply_mer_cfg(float(getattr(cfg, "merged_spec_vote_weight", 0.25)), float(getattr(cfg, "merged_spec_tf_weight", 0.35)))
            log(f"  [{set_name:9s}] Merged-Spec S2S Ablation ({time.time() - t_msa:.1f}s): " +
                " | ".join(f"{k}={v['mrr']:.4f} (H1={v['hit1_pct']:.1f}%, H25={v['hit25_pct']:.1f}%)" for k, v in merged_ablation_res.items()))

        try:
            # Save lightweight validation bundle for local offline testing on Mac (reusing spec_by_mol + C2MS-scored pools)
            bundle_path = out_dir / f"val_bundle_{set_name}.pkl"
            pickle.dump({
                "set_name": set_name,
                "mols": list(mols),
                "truth": truth,
                "tkey": tkey,
                "neutral": neutral,
                "spec_by_mol": spec_by_mol,
                "pools": pools,
            }, open(bundle_path, "wb"))
        except Exception as e_b:
            log(f"  [{set_name:9s}] warn: could not save val_bundle: {e_b!r}")

        tri_sweep_res = {}
        if bool(getattr(raw_model, "use_tri_policy_mode", False)) and not cfg.use_mass_delta_repair:
            t_sw = time.time()
            sweep_specs = [
                ("p0_v5_only", (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0),
                ("p1_v6_only", (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), 0.0),
                ("p2_v4_only", (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), 0.0),
                ("dual_v5_v6_60_40", (0.60, 0.40, 0.0), (0.60, 0.40, 0.0), 0.08),
                ("dual_v5_v6_50_50", (0.50, 0.50, 0.0), (0.50, 0.50, 0.0), 0.08),
                ("tri_50_30_20_b00", (0.50, 0.30, 0.20), (0.50, 0.30, 0.20), 0.00),
                ("tri_50_30_20_b08", (0.50, 0.30, 0.20), (0.50, 0.30, 0.20), 0.08),
                ("tri_50_30_20_b15", (0.50, 0.30, 0.20), (0.50, 0.30, 0.20), 0.15),
                ("tri_55_30_15_b08", (0.55, 0.30, 0.15), (0.55, 0.30, 0.15), 0.08),
                ("tri_60_25_15_b08", (0.60, 0.25, 0.15), (0.60, 0.25, 0.15), 0.08),
                ("tri_45_35_20_b08", (0.45, 0.35, 0.20), (0.45, 0.35, 0.20), 0.08),
                ("tri_40_40_20_b08", (0.40, 0.40, 0.20), (0.40, 0.40, 0.20), 0.08),
            ]
            for sw_name, pw, tw, pab in sweep_specs:
                apply_tri_policy_blend(pools, pw, pab, tf_pol_weights=tw)
                if cfg.use_mbr_lm_reranker:
                    score_pools_mbr_and_lm(pools, neutral, smiles_tokenizer, cfg, device, lm_prior_model=None, fallback_decoder=None)
                if cfg.use_fragment_reranker:
                    apply_pool_frag_mode(pools, cfg.frag_mode)
                if cfg.use_substructure_fp_reranker and fp_net is not None:
                    apply_pool_fp_mode(pools, cfg.fp_mode)
                rr_sw, h1_sw, h25_sw = [], [], []
                for m in mols:
                    rk_sw = rank_pool(pools.get(m, {}), neutral.get(m), frozenset(), cfg)
                    hit_sw = next((i + 1 for i, (_, ik, _) in enumerate(rk_sw) if ik == tkey[m]), None)
                    rr_sw.append(1.0 / hit_sw if hit_sw else 0.0)
                    h1_sw.append(hit_sw is not None and hit_sw <= 1)
                    h25_sw.append(hit_sw is not None and hit_sw <= 25)
                tri_sweep_res[sw_name] = {
                    "mrr": round(float(np.mean(rr_sw)), 5),
                    "hit1_pct": round(100.0 * float(np.mean(h1_sw)), 2),
                    "hit25_pct": round(100.0 * float(np.mean(h25_sw)), 2),
                }
            apply_tri_policy_blend(pools, cfg.tri_policy_weights, cfg.pol_agree_bonus)
            if cfg.use_mbr_lm_reranker:
                score_pools_mbr_and_lm(pools, neutral, smiles_tokenizer, cfg, device, lm_prior_model=None, fallback_decoder=None)
            if cfg.use_fragment_reranker:
                apply_pool_frag_mode(pools, cfg.frag_mode)
            if cfg.use_substructure_fp_reranker and fp_net is not None:
                apply_pool_fp_mode(pools, cfg.fp_mode)
            log(f"  [{set_name:9s}] Tri-Policy sweep ({time.time() - t_sw:.1f}s): " +
                " | ".join(f"{k}={v['mrr']:.4f} (H1={v['hit1_pct']:.1f}%, H25={v['hit25_pct']:.1f}%)" for k, v in tri_sweep_res.items()))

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
        out_res = {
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
        if tri_sweep_res:
            out_res["tri_policy_sweep"] = tri_sweep_res
        if frag_ablation_res:
            out_res["frag_ablation"] = frag_ablation_res
        if fp_ablation_res:
            out_res["fp_ablation"] = fp_ablation_res
        if repair_ablation_res:
            out_res["repair_ablation"] = repair_ablation_res
        return out_res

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
            for _src_b, _dst_b in (("val_bundle_swa_novel.pkl", "val_bundle_val_novel.pkl"), ("val_bundle_swa_np.pkl", "val_bundle_val_np.pkl")):
                if (out_dir / _src_b).exists():
                    shutil.copy2(out_dir / _src_b, out_dir / _dst_b)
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
    clean_sd_cpu = {
        k: v.detach().cpu()
        for k, v in raw_model.state_dict().items()
        if not k.startswith(("_aux_decoder_list.", "aux_decoders.", "aux_decoder."))
    }
    base_ckpt_meta = {
        "format": "spec2smiles_v2",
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
    }
    if bool(run_spec.get("save_ckpt", cfg.epochs > 0)) or bool(run_spec.get("download_ckpt", False)):
        torch.save({**base_ckpt_meta, "state_dict": clean_sd_cpu}, ckpt_path)
        log(f"[{name}] saved {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")
    if bool(getattr(cfg, "save_fp16_ckpt", False)) or bool(run_spec.get("download_fp16_ckpt", False)):
        fp16_path = out_dir / "spec2smiles_fp16.pt"
        fp32_buffer_keys = {n for n, _ in raw_model.named_buffers()}
        fp16_sd_cpu = {
            k: (
                v.float()
                if k in fp32_buffer_keys
                else (v.to(torch.float16) if v.is_floating_point() else v)
            )
            for k, v in clean_sd_cpu.items()
        }
        torch.save({**base_ckpt_meta, "state_dict": fp16_sd_cpu}, fp16_path)
        log(f"[{name}] saved compact FP16 checkpoint {fp16_path} ({fp16_path.stat().st_size / 1e6:.1f} MB)")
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
        if cfg.use_mbr_lm_reranker:
            score_pools_mbr_and_lm(
                test_pools, test_neutral, smiles_tokenizer, cfg, device,
                lm_prior_model=None, fallback_decoder=raw_model.smiles_decoder,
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

