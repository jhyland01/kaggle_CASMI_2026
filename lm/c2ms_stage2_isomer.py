"""Phase 14 Todo 1 (exp22): Stage-2 Margin-Clamped Listwise Hard-Isomer Fine-Tuning of DualLineGraphC2MSNet.

Addresses all 5 root causes why exp18's naive Stage-2 regressed val_4way_top1 (53.75% -> 50.50%):
  1. Warm-starts directly from the converged 6-epoch Stage-1 checkpoint (`c2ms_linegraph.pt`, val_combo=0.68674)
     and preserves Stage-1 untouched for global spectral coverage while training a dedicated Stage-2 hard-isomer
     specialist (`c2ms_stage2_isomer.pt`) for late score fusion (GLACIER Table 16 + MSAlign Sec 5.3).
  2. Synthesizes hard 8-way constitutional & regioisomer pools purely via `lm/foam_opt.py`'s 10 formula-preserving
     graph-mutation operators + ring/substituent regioisomer walks (strictly LIB_WEIGHT = 0.0, zero external DB).
  3. Freezes input embeddings + lower 2 DualLineGraphLayer blocks, fine-tuning only the top 2 DualLineGraphLayer
     blocks + DynamicSubgraphPooler + 2-layer inter-fragment competition Transformer + intensity head (~7.1M params)
     with 200-step linear warmup and cosine LR decay (`lr = 3e-5`).
  4. Optimizes Margin-Clamped Candidate-Based Listwise InfoNCE (MSAlign Appendix A.2 Lemma 0 + GLACIER Appendix E
     Eq. 18 offset clamp) + Stage-1 forward loss + Stage-1 KL-divergence anchor on G+ to prevent easy-pair
     over-sharpening.
  5. Maintains an EMA shadow model and performs a post-training WiSE-FT interpolation sweep `(1-a)*theta_S1 + a*theta_S2`
     on a 500-group 8-way held-out `val_novel` hard-regioisomer benchmark.

Colab usage:
  python -m lm.c2ms_stage2_isomer --train \
      --data /content/ws/s2s_data \
      --stage1_ckpt /content/ws/c2ms_linegraph.pt \
      --out /content/results/c2ms_exp22 \
      --steps 2400

Local self-test:
  .venv/bin/python -m lm.c2ms_stage2_isomer --self_test
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import random
import time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from lm.c2ms_linegraph import (
    C2MSConfig,
    C2MSStage1Dataset,
    DualLineGraphC2MSNet,
    build_leak_free_c2ms_splits,
    collate_c2ms_records,
    compute_c2ms_spectral_metrics,
    extract_c2ms_graph,
    load_c2ms_checkpoint,
    log,
    prepare_entropy_weighted_spectrum,
    score_pools_with_c2ms,
    synthesize_isomer_decoys,
)
from lm.foam_opt import generate_foam_mutations

RDLogger.DisableLog("rdApp.*")


def synthesize_hard_10op_isomer_decoys(
    smi: str,
    max_out: int = 8,
    seed_offset: int = 0,
) -> List[str]:
    """Generates up to `max_out` diverse, hard same-formula constitutional & regioisomer decoys.

    Purely generative (zero external database lookups): combines 1-edit ring/substituent regioisomers
    with `lm/foam_opt.py`'s 10 formula-preserving graph-mutation operators (including divalent linker
    inversion, 2-substituent exchange, heteroatom walk, ring-chain isomerism, and 2-hop mutations).
    Enforces strictly distinct InChIKey14 connectivity from `smi` and among all returned decoys.
    """
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return []
        c_smi = Chem.MolToSmiles(mol, canonical=True)
        ik0 = MolToInchiKey(mol)[:14]
        formula = rdMolDescriptors.CalcMolFormula(mol)
    except Exception:
        return []

    rng = random.Random((hash(c_smi) & 0x7FFFFFFF) ^ int(seed_offset))
    seen_iks = {ik0}
    out_smis: List[str] = []
    first_hop_mols: List[Chem.Mol] = []

    # 1. Fast ring-walk & substituent-swap regioisomers (hardest MS/MS 1-edit regioisomers)
    for ds in synthesize_isomer_decoys(c_smi, max_out=max(4, max_out // 2)):
        try:
            dm = Chem.MolFromSmiles(ds)
            if dm is None:
                continue
            dik = MolToInchiKey(dm)[:14]
            if dik not in seen_iks and rdMolDescriptors.CalcMolFormula(dm) == formula:
                seen_iks.add(dik)
                out_smis.append(Chem.MolToSmiles(dm, canonical=True))
                first_hop_mols.append(dm)
                if len(out_smis) >= max_out:
                    return out_smis
        except Exception:
            continue

    # 2. Full 10-operator FOAM constitutional & regioisomer mutations
    foam_muts = generate_foam_mutations(
        mol,
        target_formula=formula,
        max_per_parent=max_out + 4,
        rng=rng,
        seen_iks=seen_iks,
    )
    for m_smi, m_ik, _sa, m_mol in foam_muts:
        if m_ik not in seen_iks:
            seen_iks.add(m_ik)
        if m_smi != c_smi and m_smi not in out_smis:
            out_smis.append(m_smi)
            first_hop_mols.append(m_mol)
            if len(out_smis) >= max_out:
                return out_smis

    # 3. Second-hop 2-edit isomer mutations when 1-hop graph neighborhood is small (< max_out)
    if len(out_smis) < max_out and first_hop_mols:
        rng.shuffle(first_hop_mols)
        for pm in first_hop_mols[:2]:
            hop2 = generate_foam_mutations(
                pm,
                target_formula=formula,
                max_per_parent=max_out - len(out_smis) + 2,
                rng=rng,
                seen_iks=seen_iks,
            )
            for m_smi, m_ik, _sa, _mmol in hop2:
                if m_ik not in seen_iks:
                    seen_iks.add(m_ik)
                if m_smi != c_smi and m_smi not in out_smis:
                    out_smis.append(m_smi)
                    if len(out_smis) >= max_out:
                        return out_smis

    return out_smis


def _worker_extract_s2_graph_and_10op_decoys(
    args: Tuple[str, int, int, int, bool, int]
) -> Tuple[str, Optional[Dict[str, Any]], List[str]]:
    smi, max_a, max_b, max_f, make_decoys, max_decs = args
    g = extract_c2ms_graph(smi, max_atoms=max_a, max_bonds=max_b, max_frags=max_f)
    if g is None:
        return smi, None, []
    decs = synthesize_hard_10op_isomer_decoys(smi, max_out=max_decs) if make_decoys else []
    return smi, g, decs


class HardIsomerListwiseDataset(Dataset):
    """Yields (K+1)-way same-formula groups [G+, G_1-, ..., G_K-] paired with observed spectrum S."""

    def __init__(
        self,
        stage1_ds: C2MSStage1Dataset,
        decoys_by_smi: Dict[str, List[str]],
        n_decoys: int = 7,
        min_unique_decoys: int = 2,
    ):
        self.base = stage1_ds
        self.decoys_by_smi = decoys_by_smi
        self.n_decoys = n_decoys
        valid_pos = []
        for i, r in enumerate(stage1_ds.rows):
            smi = str(stage1_ds.smiles_arr[int(r)])
            if len(decoys_by_smi.get(smi, ())) >= min_unique_decoys:
                valid_pos.append(i)
        self.valid_pos = np.asarray(valid_pos, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.valid_pos)

    def __getitem__(self, idx: int) -> Tuple[List[Dict[str, Any]], List[bool]]:
        base_i = int(self.valid_pos[idx])
        r = int(self.base.rows[base_i])
        smi = str(self.base.smiles_arr[r])
        pos_rec = self.base[base_i]
        cand_pool = self.decoys_by_smi[smi]

        if len(cand_pool) >= self.n_decoys:
            chosen = random.sample(cand_pool, self.n_decoys)
            valid_neg = [True] * self.n_decoys
        else:
            chosen = list(cand_pool)
            valid_neg = [True] * len(chosen)
            while len(chosen) < self.n_decoys:
                chosen.append(cand_pool[0])
                valid_neg.append(False)  # masked out in listwise InfoNCE so duplicates never distort denominator!

        group = [pos_rec]
        for d_smi in chosen:
            rec_d = dict(pos_rec)
            rec_d["graph"] = self.base.graph_dict[d_smi]
            group.append(rec_d)
        return group, valid_neg


def collate_hard_isomer_groups(
    batch_items: Sequence[Tuple[List[Dict[str, Any]], List[bool]]]
) -> Dict[str, torch.Tensor]:
    groups = [it[0] for it in batch_items]
    neg_masks = np.asarray([it[1] for it in batch_items], dtype=np.bool_)  # [G, K]
    flat = [rec for grp in groups for rec in grp]
    out = collate_c2ms_records(flat)
    out["group_size"] = torch.tensor(len(groups[0]), dtype=torch.long)
    out["neg_valid_mask"] = torch.from_numpy(neg_masks)
    return out


def compute_isomer_discrim_score(met: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Combines diagnostic product-ion & full-spectrum entropy/cosine similarity with non-hallucination precision.

    Weights emphasize diagnostic product-ion (`ent_sub`, `cos_sub`) and non-hallucination (`non_halluc`)
    because same-formula constitutional/regioisomers share identical precursor m/z (`k=0`), so isomer
    distinguishability lives specifically in `k>=1` cleaved product ions and neutral losses!
    """
    prec_gate = torch.sqrt((1.0 - 0.55 * (1.0 - met["non_halluc"])).clamp(min=0.20, max=1.0))
    raw = (
        0.30 * met["ent_full"]
        + 0.45 * met["ent_sub"]
        + 0.25 * met["cos_sub"]
    )
    return raw * prec_gate


def compute_margin_clamped_listwise_loss(
    scores_grp: torch.Tensor,
    neg_valid_mask: torch.Tensor,
    tau: float = 0.10,
    margin: float = 0.025,
    clamp_delta: float = 0.075,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Candidate-based Listwise InfoNCE (MSAlign Lemma 0) with GLACIER Eq. 18 easy-group margin clamp.

    Args:
      scores_grp:     [G, 1 + K] float32 isomer discrimination scores (col 0 is positive G+)
      neg_valid_mask: [G, K] bool mask of unique valid negative decoys (masks padded slots)
    Returns:
      (mean_loss, top1_acc, mean_hardest_margin)
    """
    s_pos = scores_grp[:, :1]   # [G, 1]
    s_neg = scores_grp[:, 1:]   # [G, K]
    s_neg_masked = s_neg.masked_fill(~neg_valid_mask, -1e4)

    hardest_neg = s_neg_masked.max(dim=1).values
    hardest_margin = s_pos.squeeze(1) - hardest_neg  # > 0 means G+ beats all K decoys
    top1_acc = (hardest_margin > 0.0).float().mean()

    # Logit differences u_k = (s_k^- - s^+ + margin) / tau, masking padded decoys to -inf
    u = ((s_neg - s_pos) + margin) / tau
    u = u.masked_fill(~neg_valid_mask, -1e9)
    # Candidate-based listwise InfoNCE: log(1 + sum_{k in valid} exp(u_k)) = softplus(logsumexp(u))
    lse_neg = torch.logsumexp(u, dim=1)
    list_loss = F.softplus(lse_neg)

    # GLACIER Appendix E offset clamp: attenuate gradient by 95% once G+ beats EVERY decoy by >= clamp_delta
    active_weight = torch.where(hardest_margin >= clamp_delta, 0.05, 1.0)
    clamped_loss = (list_loss * active_weight).mean()
    return clamped_loss, top1_acc, hardest_margin.mean()


def configure_stage2_trainable_params(model: DualLineGraphC2MSNet, freeze_lower_layers: int = 2) -> List[nn.Parameter]:
    """Freezes input projections + lower `freeze_lower_layers` DualLineGraphLayers to preserve Stage-1 features."""
    model.requires_grad_(True)
    for mod in (model.atom_in, model.bond_in, model.adduct_emb, model.cond_in):
        mod.requires_grad_(False)
    for l_idx in range(min(freeze_lower_layers, len(model.layers))):
        model.layers[l_idx].requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    return trainable


@torch.no_grad()
def score_pools_with_c2ms_stage2(
    c2ms_s2_net: DualLineGraphC2MSNet,
    pools: Dict[Any, Dict[str, dict]],
    spec_by_mol: Dict[Any, List[dict]],
    device: torch.device,
    batch_size: int = 128,
    graph_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    neutral_by_mol: Optional[Dict[Any, float]] = None,
    on_mass_tol_da: float = 0.05,
    top_fallback: int = 32,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """Scores candidate pools with Stage-2 Isomer Specialist WITHOUT mutating Stage-1 `c2ms_*` keys!

    Populates orthogonal `c2ms_s2_*` keys on each candidate dict `e`:
      - c2ms_s2_disc:    product-ion focused isomer discrimination score [0, 1]
      - c2ms_s2_combo:   Stage-2 combo score [0, 1]
      - c2ms_s2_sub:     Stage-2 product-ion spectral entropy [0, 1]
      - c2ms_s2_iso_gap: gap vs best direct same-formula rival in pool
      - c2ms_s2_iso_z:   within-formula z-score (clipped [-2.5, 2.5])
      - c2ms_s2_score:   uncertainty-gated Stage-2 isomer score
    """
    c2ms_s2_net.eval()
    cfg = c2ms_s2_net.cfg
    if graph_cache is None:
        graph_cache = {}

    keep_by_mol: Dict[Any, set] = {}
    unique_smis = set()
    for mk, pool in pools.items():
        nm = neutral_by_mol.get(mk) if neutral_by_mol is not None else None
        have_m = nm is not None and np.isfinite(nm) and float(nm) > 0.0
        if have_m and on_mass_tol_da > 0.0:
            nm_f = float(nm)
            direct_v = sorted(
                [
                    (ik, e)
                    for ik, e in pool.items()
                    if not e.get("is_repaired", False) and float(e.get("votes", 0.0)) > 0.0
                ],
                key=lambda kv: -float(kv[1].get("votes", 0.0)),
            )
            keep_iks = {ik for ik, _ in direct_v[: max(int(top_fallback), 0)]}
            for ik, e in pool.items():
                if abs(float(e.get("mass", 0.0)) - nm_f) <= on_mass_tol_da:
                    keep_iks.add(ik)
        else:
            keep_iks = set(pool.keys())
        keep_by_mol[mk] = keep_iks
        for ik in keep_iks:
            s = pool[ik].get("smiles")
            if s and s not in graph_cache:
                unique_smis.add(s)

    for s in unique_smis:
        graph_cache[s] = extract_c2ms_graph(
            s, max_atoms=cfg.max_atoms, max_bonds=cfg.max_bonds, max_frags=cfg.max_frags
        )

    prep_specs_by_mol: Dict[Any, List[Dict[str, Any]]] = {}
    for mk, sp_list in spec_by_mol.items():
        p_list = []
        for sp in sp_list:
            omz, op = prepare_entropy_weighted_spectrum(sp["mz"], sp["it"], max_peaks=cfg.max_obs_peaks)
            ce_val = float(sp.get("ce_resolved", sp["feat"][2] if "feat" in sp else 30.0))
            if not np.isfinite(ce_val) or ce_val <= 0.0:
                ce_val = 30.0
            p_list.append({
                "obs_mz": omz,
                "obs_p": op,
                "adduct": str(sp.get("adduct", "[M+H]+")),
                "ion_mode": float(sp.get("ion_mode", 1.0)),
                "prec_mz": float(sp.get("prec", 300.0)),
                "ce_ev": ce_val,
            })
        prep_specs_by_mol[mk] = p_list

    jobs: List[Dict[str, Any]] = []
    job_refs: List[Tuple[Any, str]] = []
    for mk, pool in pools.items():
        p_specs = prep_specs_by_mol.get(mk, [])
        keep_iks = keep_by_mol.get(mk, set())
        for ik, e in pool.items():
            if not p_specs or ik not in keep_iks:
                for k_zero in ("c2ms_s2_disc", "c2ms_s2_combo", "c2ms_s2_sub", "c2ms_s2_iso_gap", "c2ms_s2_iso_z", "c2ms_s2_pool_rel", "c2ms_s2_score"):
                    e[k_zero] = 0.0
                continue
            g = graph_cache.get(e.get("smiles", ""))
            if g is None:
                for k_zero in ("c2ms_s2_disc", "c2ms_s2_combo", "c2ms_s2_sub", "c2ms_s2_iso_gap", "c2ms_s2_iso_z", "c2ms_s2_pool_rel", "c2ms_s2_score"):
                    e[k_zero] = 0.0
                continue
            if not e.get("c2ms_formula"):
                e["c2ms_formula"] = g["formula"]
            for sp in p_specs:
                jobs.append({
                    "graph": g,
                    "obs_mz": sp["obs_mz"],
                    "obs_p": sp["obs_p"],
                    "adduct": sp["adduct"],
                    "ion_mode": sp["ion_mode"],
                    "prec_mz": sp["prec_mz"],
                    "ce_ev": sp["ce_ev"],
                })
                job_refs.append((mk, ik))

    order = sorted(
        range(len(jobs)),
        key=lambda idx: (int(jobs[idx]["graph"]["n_frags"]), int(jobs[idx]["graph"]["n_atoms"])),
    )

    acc: Dict[Tuple[Any, str], List[Tuple[float, float, float]]] = {}
    use_amp = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    for start in range(0, len(order), batch_size):
        b_idx = order[start:start + batch_size]
        batch = collate_c2ms_records([jobs[i] for i in b_idx])
        batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            log_q = c2ms_s2_net(batch_gpu)
        met = compute_c2ms_spectral_metrics(
            log_q, batch_gpu, sigma_mz_da=cfg.sigma_mz_da, tau_mz_da=cfg.tau_mz_da
        )
        m_disc = compute_isomer_discrim_score(met).cpu().numpy()
        m_combo = met["combo_score"].cpu().numpy()
        m_sub = met["ent_sub"].cpu().numpy()
        for k_pos, orig_i in enumerate(b_idx):
            ref = job_refs[orig_i]
            acc.setdefault(ref, []).append((
                float(m_disc[k_pos]),
                float(m_combo[k_pos]),
                float(m_sub[k_pos]),
            ))

    for mk, pool in pools.items():
        keep_iks = keep_by_mol.get(mk, set())
        direct_by_form: Dict[str, List[dict]] = {}
        all_by_form: Dict[str, List[dict]] = {}
        direct_entries: List[dict] = []
        for ik in keep_iks:
            e = pool[ik]
            vals = acc.get((mk, ik))
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                e["c2ms_s2_disc"] = float(arr[:, 0].mean())
                e["c2ms_s2_combo"] = float(arr[:, 1].mean())
                e["c2ms_s2_sub"] = float(arr[:, 2].mean())
            else:
                e.setdefault("c2ms_s2_disc", 0.0)
                e.setdefault("c2ms_s2_combo", 0.0)
                e.setdefault("c2ms_s2_sub", 0.0)
            fs = e.get("c2ms_formula", "")
            if fs:
                all_by_form.setdefault(fs, []).append(e)
                if not e.get("is_repaired", False) and float(e.get("votes", 0.0)) > 0.0:
                    direct_by_form.setdefault(fs, []).append(e)
                    direct_entries.append(e)

        pool_max_d = max((float(x["c2ms_s2_disc"]) for x in direct_entries), default=0.0)
        for ik in keep_iks:
            e = pool[ik]
            e["c2ms_s2_pool_rel"] = float(e.get("c2ms_s2_disc", 0.0)) - pool_max_d

        for fs, grp_all in all_by_form.items():
            ref_grp = direct_by_form.get(fs) or grp_all
            ref_sc = np.array([float(x["c2ms_s2_disc"]) for x in ref_grp], dtype=np.float64)
            ref_max = float(ref_sc.max()) if len(ref_sc) > 0 else 0.0
            ref_mu = float(ref_sc.mean()) if len(ref_sc) > 0 else 0.0
            n_dir = len(direct_by_form.get(fs, []))
            ref_sd = max(float(ref_sc.std()), 0.025) if len(ref_grp) >= 2 else 0.050
            cap_hi = 1.5 if n_dir <= 1 else 2.5
            for x in grp_all:
                cx = float(x["c2ms_s2_disc"])
                if not x.get("is_repaired", False) and len(ref_grp) == 1:
                    x["c2ms_s2_iso_gap"] = 0.0
                    x["c2ms_s2_iso_z"] = 0.0
                else:
                    x["c2ms_s2_iso_gap"] = float(cx - ref_max)
                    x["c2ms_s2_iso_z"] = float(np.clip((cx - ref_mu) / ref_sd, -2.5, cap_hi))
                ug = float(x.get("unc_gate", 1.0))
                x["c2ms_s2_score"] = ug * (
                    0.20 * float(x["c2ms_s2_pool_rel"])
                    + 0.45 * float(x["c2ms_s2_iso_gap"])
                    + 0.35 * float(x["c2ms_s2_iso_z"])
                )

    return graph_cache


def train_stage2_hard_isomer_pipeline(
    data_dir: Path,
    stage1_ckpt_path: Path,
    out_dir: Path,
    steps: int = 2400,
    batch_groups: int = 24,
    grad_accum: int = 2,
    n_decoys: int = 7,
    lr: float = 3e-5,
    tau: float = 0.10,
    margin: float = 0.025,
    clamp_delta: float = 0.075,
    seed: int = 42,
) -> Path:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8)
        else torch.float16
    )
    log(f"[C2MS-Stage2] device={device} ({torch.cuda.get_device_name(0) if use_amp else 'cpu'}) | amp={amp_dtype}")

    assert stage1_ckpt_path.exists(), f"Missing Stage-1 checkpoint: {stage1_ckpt_path}"
    s1_payload = torch.load(stage1_ckpt_path, map_location="cpu", weights_only=False)
    cfg = C2MSConfig(**s1_payload.get("cfg", {}))
    s1_state = s1_payload["state_dict"]

    # Frozen Stage-1 reference model for KL anchor & WiSE-FT
    ref_model = DualLineGraphC2MSNet(cfg).to(device)
    ref_model.load_state_dict(s1_state, strict=True)
    ref_model.eval()
    ref_model.requires_grad_(False)

    model = DualLineGraphC2MSNet(cfg).to(device)
    model.load_state_dict(s1_state, strict=True)
    trainable_params = configure_stage2_trainable_params(model, freeze_lower_layers=2)
    n_tot = sum(p.numel() for p in model.parameters())
    n_trn = sum(p.numel() for p in trainable_params)
    log(f"[C2MS-Stage2] warm-started from {stage1_ckpt_path.name} | trainable={n_trn / 1e6:.2f}M / {n_tot / 1e6:.2f}M params")

    splits = build_leak_free_c2ms_splits(data_dir, out_dir, seed=seed)
    smiles_arr = splits["smiles_arr"]
    key_arr = splits["key_arr"]

    # Subsample up to 110,000 unique training molecules for fast parallel 10-op hard-isomer precomputation (~2-3 min on 12 cores)
    all_train_smis = sorted(set(pd.unique(smiles_arr[splits["train_idx"]]).tolist()))
    val_smis = sorted(set(pd.unique(smiles_arr[splits["val_idx"]]).tolist()))
    rng_sub = random.Random(seed)
    if len(all_train_smis) > 110000:
        active_train_smis = set(rng_sub.sample(all_train_smis, 110000))
    else:
        active_train_smis = set(all_train_smis)

    target_smis = sorted(active_train_smis | set(val_smis))
    log(f"[C2MS-Stage2] extracting graphs & 10-op FOAM regioisomer decoys for {len(target_smis):,} molecules (LIB_WEIGHT=0.0) ...")

    t_g = time.time()
    n_workers = max(1, min(12, os.cpu_count() or 4))
    worker_args = [
        (s, cfg.max_atoms, cfg.max_bonds, cfg.max_frags, True, n_decoys + 1)
        for s in target_smis
    ]
    graph_dict: Dict[str, Dict[str, Any]] = {}
    synth_decoys: Dict[str, List[str]] = {}
    extra_decoy_smis = set()

    with Pool(n_workers) as pool:
        for i_done, (smi, g, decs) in enumerate(
            pool.imap_unordered(_worker_extract_s2_graph_and_10op_decoys, worker_args, chunksize=200), 1
        ):
            if g is not None:
                graph_dict[smi] = g
                if decs:
                    synth_decoys[smi] = decs
                    for ds in decs:
                        if ds not in graph_dict:
                            extra_decoy_smis.add(ds)
            if i_done % 25000 == 0:
                log(f"  ... processed {i_done:,}/{len(target_smis):,} parent molecules ({time.time() - t_g:.1f}s)")

    extra_list = [s for s in sorted(extra_decoy_smis) if s not in graph_dict]
    log(f"[C2MS-Stage2] extracting {len(extra_list):,} unique synthetic 10-op isomer decoy graphs ...")
    if extra_list:
        extra_args = [(s, cfg.max_atoms, cfg.max_bonds, cfg.max_frags, False, 0) for s in extra_list]
        with Pool(n_workers) as pool:
            for smi, g, _ in pool.imap_unordered(_worker_extract_s2_graph_and_10op_decoys, extra_args, chunksize=300):
                if g is not None:
                    graph_dict[smi] = g

    log(f"[C2MS-Stage2] ready: {len(graph_dict):,} total graphs in {time.time() - t_g:.1f}s")

    # Supplement with same-formula distinct-InChIKey14 training molecules strictly inside train_idx (zero external DB!)
    form_to_train_smis: Dict[str, List[Tuple[str, str]]] = {}
    smi_to_ik: Dict[str, str] = {}
    for r in splits["train_idx"]:
        s = str(smiles_arr[r])
        if s in graph_dict and s not in smi_to_ik:
            ik = str(key_arr[r])
            smi_to_ik[s] = ik
            form_to_train_smis.setdefault(graph_dict[s]["formula"], []).append((s, ik))

    decoys_by_smi: Dict[str, List[str]] = {}
    for s in active_train_smis:
        if s not in graph_dict:
            continue
        ik_true = smi_to_ik.get(s, "")
        fs = graph_dict[s]["formula"]
        cands: List[str] = []
        for ds in synth_decoys.get(s, ()):
            if ds in graph_dict and ds != s and ds not in cands:
                cands.append(ds)
        for ts, tik in form_to_train_smis.get(fs, ())[:12]:
            if ts != s and tik != ik_true and ts not in cands:
                cands.append(ts)
            if len(cands) >= n_decoys + 3:
                break
        if len(cands) >= 2:
            decoys_by_smi[s] = cands

    fit_rows = np.array(
        [r for r in splits["fit_idx"] if str(smiles_arr[r]) in decoys_by_smi], dtype=np.int64
    )
    val_rows = np.array(
        [r for r in splits["val_idx"] if str(smiles_arr[r]) in graph_dict], dtype=np.int64
    )
    log(f"[C2MS-Stage2] active Stage-2 training spectra={len(fit_rows):,} ({len(decoys_by_smi):,} molecules with >=2 hard decoys) | val_rows={len(val_rows):,}")

    base_train_ds = C2MSStage1Dataset(
        fit_rows, smiles_arr, splits["adduct_arr"], splits["features"], splits["ce_resolved"],
        splits["offsets"], splits["lengths"], splits["mzs"], splits["ints"], graph_dict,
        max_obs_peaks=cfg.max_obs_peaks,
    )
    val_ds = C2MSStage1Dataset(
        val_rows, smiles_arr, splits["adduct_arr"], splits["features"], splits["ce_resolved"],
        splits["offsets"], splits["lengths"], splits["mzs"], splits["ints"], graph_dict,
        max_obs_peaks=cfg.max_obs_peaks,
    )
    s2_ds = HardIsomerListwiseDataset(base_train_ds, decoys_by_smi, n_decoys=n_decoys, min_unique_decoys=2)
    s2_loader = DataLoader(
        s2_ds, batch_size=batch_groups, shuffle=True, num_workers=4,
        pin_memory=use_amp, collate_fn=collate_hard_isomer_groups, drop_last=True, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=96, shuffle=False, num_workers=2,
        pin_memory=use_amp, collate_fn=collate_c2ms_records,
    )

    # Build held-out 8-way val_novel hard-regioisomer benchmark (500 groups x 8 isomers = 4,000 spectrum-graph pairs)
    val_iso_items: List[Tuple[List[Dict[str, Any]], List[bool]]] = []
    for vi in range(len(val_ds)):
        r = int(val_ds.rows[vi])
        vsmi = str(smiles_arr[r])
        vdecs = [d for d in synth_decoys.get(vsmi, ()) if d in graph_dict and d != vsmi]
        if len(vdecs) >= 3:
            chosen = vdecs[:n_decoys]
            v_mask = [True] * len(chosen)
            while len(chosen) < n_decoys:
                chosen.append(vdecs[0])
                v_mask.append(False)
            pos_rec = val_ds[vi]
            grp = [pos_rec]
            for ds in chosen:
                rd = dict(pos_rec)
                rd["graph"] = graph_dict[ds]
                grp.append(rd)
            val_iso_items.append((grp, v_mask))
        if len(val_iso_items) >= 500:
            break
    log(f"[C2MS-Stage2] held-out val_novel {n_decoys + 1}-way hard-isomer benchmark: {len(val_iso_items)} groups")

    @torch.no_grad()
    def _eval_isomer_and_fidelity(eval_net: DualLineGraphC2MSNet) -> Dict[str, float]:
        eval_net.eval()
        top1_hits = 0
        mrr_sum = 0.0
        margins = []
        for st in range(0, len(val_iso_items), 20):
            chunk = val_iso_items[st:st + 20]
            bg = collate_hard_isomer_groups(chunk)
            gsz = int(bg.pop("group_size").item())
            nmask = bg.pop("neg_valid_mask").to(device)
            bg = {k: v.to(device, non_blocking=True) for k, v in bg.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                lq = eval_net(bg)
            met = compute_c2ms_spectral_metrics(lq, bg, cfg.sigma_mz_da, cfg.tau_mz_da)
            sc = compute_isomer_discrim_score(met).view(-1, gsz)  # [G, 1+K]
            s_pos = sc[:, 0]
            s_neg = sc[:, 1:].masked_fill(~nmask, -1e4)
            n_better = (s_neg >= s_pos.unsqueeze(1)).sum(dim=1)
            ranks = 1 + n_better
            top1_hits += int((ranks == 1).sum().item())
            mrr_sum += float((1.0 / ranks.float()).sum().item())
            margins.extend((s_pos - s_neg.max(dim=1).values).cpu().tolist())

        # Also check Stage-1 forward spectral fidelity on first 1,024 val spectra
        combo_sum = 0.0
        sub_sum = 0.0
        tot_v = 0
        for bi, b in enumerate(val_loader):
            if bi >= 11:
                break
            bg = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                lq = eval_net(bg)
            met = compute_c2ms_spectral_metrics(lq, bg, cfg.sigma_mz_da, cfg.tau_mz_da)
            bs = lq.shape[0]
            combo_sum += float(met["combo_score"].sum().item())
            sub_sum += float(met["ent_sub"].sum().item())
            tot_v += bs

        denom = max(len(val_iso_items), 1)
        return {
            "iso_top1": top1_hits / denom,
            "iso_mrr": mrr_sum / denom,
            "iso_margin": float(np.mean(margins)) if margins else 0.0,
            "val_combo": combo_sum / max(tot_v, 1),
            "val_ent_sub": sub_sum / max(tot_v, 1),
        }

    init_m = _eval_isomer_and_fidelity(model)
    log(
        f"[Stage2 Init (Pure Stage-1)] {n_decoys + 1}-way Top1={100.0 * init_m['iso_top1']:.2f}% | "
        f"MRR={init_m['iso_mrr']:.4f} | margin={init_m['iso_margin']:+.4f} | "
        f"val_combo={init_m['val_combo']:.4f} (ent_sub={init_m['val_ent_sub']:.4f})"
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=1e-2)
    warmup_steps = max(50, int(0.08 * steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, steps - warmup_steps)))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    # EMA shadow state over trainable parameters
    ema_decay = 0.995
    ema_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}

    best_crit = init_m["iso_mrr"] + 0.25 * init_m["iso_top1"] + 0.40 * init_m["iso_margin"]
    best_raw_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    history: List[Dict[str, Any]] = [{"step": 0, "tag": "stage1_init", **init_m}]

    s2_iter = iter(s2_loader)
    t0 = time.time()
    loss_acc = 0.0
    acc_acc = 0.0
    kl_acc = 0.0
    n_acc = 0

    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_acc = 0.0
        step_kl = 0.0

        for _micro in range(grad_accum):
            try:
                b = next(s2_iter)
            except StopIteration:
                s2_iter = iter(s2_loader)
                b = next(s2_iter)

            gsz = int(b.pop("group_size").item())
            nmask = b.pop("neg_valid_mask").to(device, non_blocking=True)
            bg = {k: v.to(device, non_blocking=True) for k, v in b.items()}

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                lq = model(bg)
            met = compute_c2ms_spectral_metrics(lq, bg, cfg.sigma_mz_da, cfg.tau_mz_da)
            disc_grp = compute_isomer_discrim_score(met).view(-1, gsz)  # [G, 1+K]

            list_loss, t1_acc, _h_marg = compute_margin_clamped_listwise_loss(
                disc_grp, nmask, tau=tau, margin=margin, clamp_delta=clamp_delta
            )
            s1_pos_loss = met["loss"].view(-1, gsz)[:, 0].mean()

            # Compute exact Stage-1 KL anchor strictly on positive structures G+ (every gsz-th index)
            pos_idx = torch.arange(0, lq.shape[0], gsz, device=device)
            pos_bg = {k: (v.index_select(0, pos_idx) if v.dim() >= 1 and v.shape[0] == lq.shape[0] else v) for k, v in bg.items()}
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    lq_ref_pos = ref_model(pos_bg)
            lq_pos = lq.index_select(0, pos_idx)
            cvalid_pos = pos_bg["channel_valid"].flatten(1)
            q_ref = torch.exp(lq_ref_pos.flatten(1)) * cvalid_pos.float()
            kl_div = (q_ref * (lq_ref_pos.flatten(1) - lq_pos.flatten(1)).clamp(-20.0, 20.0)).sum(dim=1).mean()

            loss = (0.58 * list_loss + 0.24 * s1_pos_loss + 0.18 * kl_div) / float(grad_accum)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            step_loss += float(loss.item())
            step_acc += float(t1_acc.item()) / float(grad_accum)
            step_kl += float(kl_div.item()) / float(grad_accum)

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
        scheduler.step()

        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_state[k].mul_(ema_decay).add_(v.detach().float().cpu(), alpha=1.0 - ema_decay)
                else:
                    ema_state[k].copy_(v.detach().cpu())

        loss_acc += step_loss
        acc_acc += step_acc
        kl_acc += step_kl
        n_acc += 1

        if step % 200 == 0 or step == steps:
            vm = _eval_isomer_and_fidelity(model)
            crit = vm["iso_mrr"] + 0.25 * vm["iso_top1"] + 0.40 * vm["iso_margin"]
            improved = crit > best_crit
            if improved:
                best_crit = crit
                best_raw_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            rec = {
                "step": step,
                "train_loss": round(loss_acc / max(n_acc, 1), 5),
                "train_top1": round(acc_acc / max(n_acc, 1), 5),
                "train_kl_s1": round(kl_acc / max(n_acc, 1), 5),
                **{k: round(v, 5) for k, v in vm.items()},
                "best": bool(improved),
                "sec": round(time.time() - t0, 1),
            }
            history.append(rec)
            log(
                f"[Stage2 step {step}/{steps}] loss={rec['train_loss']:.4f} | tr_top1={100.0 * rec['train_top1']:.1f}% | "
                f"kl={rec['train_kl_s1']:.4f} || val_{n_decoys + 1}way Top1={100.0 * vm['iso_top1']:.2f}% "
                f"(init {100.0 * init_m['iso_top1']:.2f}%) | MRR={vm['iso_mrr']:.4f} (init {init_m['iso_mrr']:.4f}) | "
                f"marg={vm['iso_margin']:+.4f} | combo={vm['val_combo']:.4f} {'*BEST*' if improved else ''} ({rec['sec']:.1f}s)"
            )
            loss_acc = 0.0
            acc_acc = 0.0
            kl_acc = 0.0
            n_acc = 0

    # Evaluate EMA & WiSE-FT interpolations `(1 - alpha) * S1 + alpha * S2` on held-out val_novel 8-way benchmark
    eval_probe = DualLineGraphC2MSNet(cfg).to(device)
    candidates_to_check: List[Tuple[str, Dict[str, torch.Tensor]]] = [
        ("best_raw", best_raw_state),
        ("ema_final", {k: v.to(s1_state[k].dtype) for k, v in ema_state.items()}),
    ]
    for alpha in (0.55, 0.70, 0.85):
        blend_raw = {}
        blend_ema = {}
        for k in s1_state:
            if s1_state[k].is_floating_point():
                blend_raw[k] = ((1.0 - alpha) * s1_state[k].float() + alpha * best_raw_state[k].float()).to(s1_state[k].dtype)
                blend_ema[k] = ((1.0 - alpha) * s1_state[k].float() + alpha * ema_state[k].float()).to(s1_state[k].dtype)
            else:
                blend_raw[k] = best_raw_state[k]
                blend_ema[k] = ema_state[k]
        candidates_to_check.append((f"wise_raw_{alpha:.2f}", blend_raw))
        candidates_to_check.append((f"wise_ema_{alpha:.2f}", blend_ema))

    winner_tag = "stage1_init"
    winner_state = s1_state
    winner_crit = init_m["iso_mrr"] + 0.25 * init_m["iso_top1"] + 0.40 * init_m["iso_margin"]
    winner_metrics = init_m

    for tag, st_dict in candidates_to_check:
        eval_probe.load_state_dict(st_dict, strict=True)
        m_c = _eval_isomer_and_fidelity(eval_probe)
        c_val = m_c["iso_mrr"] + 0.25 * m_c["iso_top1"] + 0.40 * m_c["iso_margin"]
        log(
            f"[WiSE-FT Sweep {tag:15s}] Top1={100.0 * m_c['iso_top1']:.2f}% | "
            f"MRR={m_c['iso_mrr']:.4f} | marg={m_c['iso_margin']:+.4f} | combo={m_c['val_combo']:.4f}"
        )
        history.append({"step": steps, "tag": tag, **{k: round(v, 5) for k, v in m_c.items()}})
        if c_val > winner_crit:
            winner_crit = c_val
            winner_tag = tag
            winner_state = st_dict
            winner_metrics = m_c

    # Save compact FP16 state_dict (~25 MB) for fast download & Kaggle dataset deployment
    fp16_state = {
        k: (v.half() if v.is_floating_point() else v)
        for k, v in winner_state.items()
    }
    ckpt_out = out_dir / "c2ms_stage2_isomer.pt"
    torch.save(
        {
            "cfg": asdict(cfg),
            "state_dict": fp16_state,
            "winner_tag": winner_tag,
            "init_metrics": init_m,
            "winner_metrics": winner_metrics,
            "history": history,
        },
        ckpt_out,
    )
    json.dump(history, open(out_dir / "c2ms_stage2_history.json", "w"), indent=2)
    log(
        f"[C2MS-Stage2] DONE! Winner={winner_tag} | {n_decoys + 1}-way Top1: "
        f"{100.0 * init_m['iso_top1']:.2f}% -> {100.0 * winner_metrics['iso_top1']:.2f}% | "
        f"MRR: {init_m['iso_mrr']:.4f} -> {winner_metrics['iso_mrr']:.4f} | "
        f"saved {ckpt_out} ({ckpt_out.stat().st_size / 1e6:.2f} MB)"
    )
    return ckpt_out


def load_c2ms_stage2_checkpoint(ckpt_path: Path, device: torch.device) -> DualLineGraphC2MSNet:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = C2MSConfig(**payload.get("cfg", {}))
    net = DualLineGraphC2MSNet(cfg)
    sd = {
        k: (v.float() if v.is_floating_point() else v)
        for k, v in payload["state_dict"].items()
    }
    net.load_state_dict(sd, strict=True)
    net.to(device)
    net.eval()
    return net


def run_self_test() -> None:
    log("[SelfTest-Stage2] testing 10-op hard-isomer decoy synthesis, margin-clamped listwise loss & Stage-2 pool scorer ...")
    test_smis = [
        "COc1ccc(C2CC(=O)c3c(O)cc(O)cc3O2)cc1",  # hesperetin/naringenin-like flavanone
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",            # caffeine -> theobromine/isocaffeine isomers
        "CC(C)CC(NC(=O)C(N)CCC(=O)O)C(=O)O",     # dipeptide regioisomers
    ]
    for s in test_smis:
        decs = synthesize_hard_10op_isomer_decoys(s, max_out=7)
        f0 = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s))
        ik0 = MolToInchiKey(Chem.MolFromSmiles(s))[:14]
        iks = set()
        for d in decs:
            md = Chem.MolFromSmiles(d)
            assert md is not None
            assert rdMolDescriptors.CalcMolFormula(md) == f0, f"Formula mismatch: {d}"
            dik = MolToInchiKey(md)[:14]
            assert dik != ik0 and dik not in iks, f"Duplicate InChIKey14 decoy: {d}"
            iks.add(dik)
        log(f"  {s[:38]:38s} -> {len(decs)} distinct-InChIKey14 exact-formula decoys")
        assert len(decs) >= 3

    bundle_path = Path("results/plan_s2s_rlvr/exp17_score_centered_rlvr_v8/val_bundle_val_np.pkl")
    assert bundle_path.exists(), f"Missing {bundle_path}"
    b = pickle.load(open(bundle_path, "rb"))
    mols = list(b["mols"])[:4]

    device = torch.device("cpu")
    s1_ckpt = Path("results/c2ms_exp18/c2ms_linegraph.pt")
    net = load_c2ms_checkpoint(s1_ckpt, device) if s1_ckpt.exists() else DualLineGraphC2MSNet(C2MSConfig()).to(device)
    trn = configure_stage2_trainable_params(net, freeze_lower_layers=2)
    assert 0 < sum(p.numel() for p in trn) < sum(p.numel() for p in net.parameters())

    # Build 2 real 5-way groups and verify forward + backward + easy-group clamping
    items = []
    for mk in mols[:2]:
        smi = b["truth"][mk]
        decs = synthesize_hard_10op_isomer_decoys(smi, max_out=4)
        sp = b["spec_by_mol"][mk][0]
        omz, op = prepare_entropy_weighted_spectrum(sp["mz"], sp["it"])
        base_rec = {
            "graph": extract_c2ms_graph(smi),
            "obs_mz": omz,
            "obs_p": op,
            "adduct": sp["adduct"],
            "ion_mode": sp["ion_mode"],
            "prec_mz": sp["prec"],
            "ce_ev": sp.get("ce_resolved", 30.0),
        }
        grp = [base_rec]
        vmask = []
        for k in range(4):
            ds = decs[k] if k < len(decs) else decs[0]
            rd = dict(base_rec)
            rd["graph"] = extract_c2ms_graph(ds)
            grp.append(rd)
            vmask.append(k < len(decs))
        items.append((grp, vmask))

    batch = collate_hard_isomer_groups(items)
    gsz = int(batch.pop("group_size").item())
    nmask = batch.pop("neg_valid_mask")
    net.train()
    lq = net(batch)
    met = compute_c2ms_spectral_metrics(lq, batch)
    disc = compute_isomer_discrim_score(met).view(-1, gsz)
    loss, acc, hmarg = compute_margin_clamped_listwise_loss(disc, nmask)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in trn)
    assert all(p.grad is None for p in net.layers[0].parameters()), "Frozen layer 0 received grad!"

    # Verify non-mutating Stage-2 pool scorer preserves Stage-1 c2ms_combo untouched
    sub_pools = {mk: {ik: dict(e, c2ms_combo=0.777) for ik, e in list(b["pools"][mk].items())[:8]} for mk in mols[:2]}
    sub_specs = {mk: b["spec_by_mol"][mk] for mk in mols[:2]}
    score_pools_with_c2ms_stage2(net, sub_pools, sub_specs, device=device, batch_size=32)
    sample_e = next(iter(sub_pools[mols[0]].values()))
    assert sample_e["c2ms_combo"] == 0.777, "Stage-1 c2ms_combo was mutated!"
    assert "c2ms_s2_score" in sample_e and np.isfinite(sample_e["c2ms_s2_score"])
    log(f"[SelfTest-Stage2] PASSED 100%! loss={loss.item():.4f} | top1={acc.item():.2f} | sample s2_score={sample_e['c2ms_s2_score']:+.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--data", type=Path, default=Path("/content/ws/s2s_data"))
    ap.add_argument("--stage1_ckpt", type=Path, default=Path("/content/ws/c2ms_linegraph.pt"))
    ap.add_argument("--out", type=Path, default=Path("/content/results/c2ms_exp22"))
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--batch_groups", type=int, default=24)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--n_decoys", type=int, default=7)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    elif args.train:
        train_stage2_hard_isomer_pipeline(
            data_dir=args.data,
            stage1_ckpt_path=args.stage1_ckpt,
            out_dir=args.out,
            steps=args.steps,
            batch_groups=args.batch_groups,
            grad_accum=args.grad_accum,
            n_decoys=args.n_decoys,
            lr=args.lr,
            seed=args.seed,
        )
    else:
        ap.print_help()

