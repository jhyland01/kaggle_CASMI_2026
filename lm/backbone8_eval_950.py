"""Zero-Leakage 950-Molecule (All-450 + Hard-NP-500) Discovery & Cross-Rescoring Engine for Backbone-8.

Evaluates any `Backbone-8` (`DCASpectralSmilesTransformer`) FP16 checkpoint cleanly across all 950
benchmark molecules (`All-450` + `Hard-NP-500`) with LIB_WEIGHT = 0.0:
  1. Per-spectrum multi-temperature de-novo rollouts (`S = 48` per spectrum)
  2. Multi-spectrum MoE+PoE consensus rollouts (`S_cons = 16` per molecule when M >= 2)
  3. Merged-spectrum rollouts (`S_mer = 24` per molecule when M >= 2)
  4. Full Cross-Backbone Teacher-Forced Log-Likelihood Rescoring (`b8_tf_lp`, `b8_tf_mlp`,
     `b8_tf_prob`, `b8_merged_tf_lp`) across ALL existing `v69`/`v76` pool candidates AND ALL newly
     discovered `Backbone-8` candidates!
  5. Optional forward `C2MS-v2` (`swa` + `stage2`) & `C2MS-v3` (`swa` + `stage2`) + `IsoPhys`
     scoring on all brand-new `Backbone-8` candidates so `eval_phase25_v79_6gates.py` runs
     100% apples-to-apples Official 6-Gate verification against `v76` (`0.220` LB champion).
"""
from __future__ import annotations

import argparse
import gzip
import importlib
import json
import math
import os
import pickle
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.core as _nc

sys.modules.setdefault("numpy._core", _nc)
for _sub in ("numeric", "multiarray", "umath", "fromnumeric", "_multiarray_umath", "overrides", "shape_base"):
    if f"numpy._core.{_sub}" not in sys.modules:
        try:
            sys.modules[f"numpy._core.{_sub}"] = importlib.import_module(f"numpy.core.{_sub}")
        except Exception:
            pass

from rdkit import Chem, RDLogger
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dca_residual import DCASmilesDecoder, DCASpectralSmilesTransformer  # noqa: E402
from s2s_train import (  # noqa: E402
    RobustFeatureScaler,
    S2SConfig,
    SmilesTokenizer,
    merge_molecule_peaks,
    parse_candidate,
)

RDLogger.DisableLog("rdApp.*")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_backbone8_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[DCASpectralSmilesTransformer, SmilesTokenizer, RobustFeatureScaler, Dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mc = ck["model_config"]
    dc = ck["dca_config"]
    tok = SmilesTokenizer(dict(ck["token_to_id"]))
    sc_d = ck["scaler"]
    scaler = RobustFeatureScaler(sc_d["median"], sc_d["scale"], sc_d.get("clip", 100.0))

    cfg = S2SConfig(
        in_features=int(mc["in_features"]),
        d_model=int(mc["d_model"]),
        nhead=int(mc["nhead"]),
        num_encoder_layers=int(mc["num_encoder_layers"]),
        num_decoder_layers=int(mc["num_decoder_layers"]),
        dim_feedforward=int(mc["dim_feedforward"]),
        ff_mult=float(mc["ff_mult"]),
        decoder_mlp=str(mc["decoder_mlp"]),
        decoder_pos=str(mc["decoder_pos"]),
        dropout=0.0,
        max_smiles_len=int(mc["max_smiles_len"]),
        max_mz=float(mc["max_mz"]),
        n_prec_tokens=int(mc["n_prec_tokens"]),
        encoder_arch=str(mc["encoder_arch"]),
        d_edge=int(mc["d_edge"]),
        n_tri_peaks=int(mc["n_tri_peaks"]),
        use_phys_obs_encoder=bool(mc["use_phys_obs_encoder"]),
        use_formula_aux_head=bool(mc["use_formula_aux_head"]),
        use_multi_temp_schedule=True,
        lib_weight=0.0,
    )
    model = DCASpectralSmilesTransformer(
        vocab_size=len(tok),
        cfg=cfg,
        pad_idx=tok.pad_idx,
        bos_idx=tok.bos_idx,
        eos_idx=tok.eos_idx,
        use_encoder_dca=bool(dc["use_encoder_dca"]),
        use_spec_mem_dca=bool(dc["use_spec_mem_dca"]),
        use_decoder_dca=bool(dc["use_decoder_dca"]),
        use_kmd_vernier=bool(dc.get("use_kmd_vernier", False)),
        use_dyn_range_peak_feats=bool(dc.get("use_dyn_range_peak_feats", False)),
        decoder_dca_granularity=str(dc.get("decoder_dca_granularity", "sublayer")),
        dca_max_dyn=float(dc.get("dca_max_dyn", 2.0)),
    )
    # CRITICAL: Restore exact FP32/FP64 deterministic physics buffers (fourier_v3.high_inv_wl up to
    # 62,831 rad/Da, feat_median/feat_scale, mz_rope.inv_wl, edge_wavelengths) rather than loading
    # FP16-rounded buffer copies, which would corrupt high-frequency mass Fourier phases by ~15.86 rad/Da!
    with torch.no_grad():
        model.feat_median.copy_(torch.from_numpy(np.asarray(scaler.median, dtype=np.float32)))
        model.feat_scale.copy_(torch.from_numpy(np.asarray(scaler.scale, dtype=np.float32)))
    buf_names = {n for n, _ in model.named_buffers()}
    exact_bufs = {n: b.detach().clone() for n, b in model.state_dict().items() if n in buf_names}
    sd = {
        k: (exact_bufs[k] if k in exact_bufs else (v.float() if v.is_floating_point() else v))
        for k, v in ck["state_dict"].items()
    }
    model.load_state_dict(sd, strict=True)
    assert abs(float(model.fourier_v3.high_inv_wl.max().item()) - 62831.8594) < 0.1, (
        f"Corrupted fourier_v3.high_inv_wl: {model.fourier_v3.high_inv_wl.max().item()}"
    )
    assert abs(float(model.feat_median[1].item()) - float(scaler.median[1])) < 1e-4, "feat_median mismatch!"
    model.to(device).eval()
    return model, tok, scaler, ck


def prep_single_spec(sp: dict, scaler: RobustFeatureScaler, max_peaks: int = 128, min_rel: float = 0.002, min_keep: int = 8):
    rf = np.nan_to_num(np.asarray(sp["feat"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    if "ce_resolved" in sp and sp["ce_resolved"] is not None and np.isfinite(sp["ce_resolved"]):
        rf[2] = float(sp["ce_resolved"])
    feat = scaler.transform(rf)

    mz = np.asarray(sp["mz"], dtype=np.float32).copy()
    it = np.asarray(sp["it"], dtype=np.float32).copy()
    k = len(mz)
    if k > 0:
        imax = float(it.max())
        if imax > 0.0:
            it = it / imax
        if min_rel > 0.0 and k > min_keep:
            km = it >= min_rel
            if int(km.sum()) >= min_keep:
                mz, it = mz[km], it[km]
            else:
                ti = np.argpartition(-it, min_keep)[:min_keep]
                ti = ti[np.argsort(mz[ti])]
                mz, it = mz[ti], it[ti]
            k = len(mz)
    if k > max_peaks:
        ti = np.argpartition(-it, max_peaks)[:max_peaks]
        ti = ti[np.argsort(mz[ti])]
        mz, it = mz[ti], it[ti]
        k = max_peaks
    return feat, mz, it, k, rf


def build_merged_spec_item(sp_list: List[dict], scaler: RobustFeatureScaler, max_peaks: int = 128, min_rel: float = 0.002):
    if len(sp_list) < 2:
        return None
    # Group by (ion_mode, rounded precursor_mz) and merge largest homogeneous adduct group (exact s2s_train recipe)
    grps: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
    for sp in sp_list:
        im = int(round(float(sp.get("ion_mode", sp["feat"][0]))))
        pm = int(round(float(sp.get("prec", sp["feat"][1])) * 5.0))
        grps[(im, pm)].append(sp)
    best_grp = max(grps.values(), key=len)
    if len(best_grp) < 2:
        return None
    mzs_g = [np.asarray(s["mz"], dtype=np.float32) for s in best_grp if len(s["mz"]) > 0]
    ints_g = [np.asarray(s["it"], dtype=np.float32) for s in best_grp if len(s["mz"]) > 0]
    if len(mzs_g) < 2:
        return None
    m_mer, i_mer = merge_molecule_peaks(mzs_g, ints_g, merge_tol_da=0.005, max_peaks=max_peaks, min_rel_int=min_rel)
    if len(m_mer) < 4:
        return None
    rfs = []
    for s in best_grp:
        rf = np.nan_to_num(np.asarray(s["feat"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
        if "ce_resolved" in s and s["ce_resolved"] is not None and np.isfinite(s["ce_resolved"]):
            rf[2] = float(s["ce_resolved"])
        rfs.append(rf)
    rf_m = np.mean(np.stack(rfs, axis=0), axis=0).astype(np.float32)
    return scaler.transform(rf_m), m_mer.astype(np.float32), i_mer.astype(np.float32), len(m_mer)


def pack_spec_tensors(items: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]], device: torch.device):
    B = len(items)
    max_k = max(max(it[3] for it in items), 1)
    feats = torch.from_numpy(np.stack([it[0] for it in items], axis=0)).to(device)
    lens = torch.tensor([it[3] for it in items], dtype=torch.long, device=device)
    mzs = torch.zeros((B, max_k), dtype=torch.float32, device=device)
    ints = torch.zeros((B, max_k), dtype=torch.float32, device=device)
    for i, (_, mz, it, k) in enumerate(items):
        if k > 0:
            mzs[i, :k] = torch.from_numpy(mz)
            ints[i, :k] = torch.from_numpy(it)
    return feats, mzs, ints, lens


@torch.no_grad()
def teacher_force_score_for_spec(
    model: DCASpectralSmilesTransformer,
    tok: SmilesTokenizer,
    spec_item: Tuple[np.ndarray, np.ndarray, np.ndarray, int],
    smiles_list: List[str],
    device: torch.device,
    amp_dtype: torch.dtype,
    chunk_size: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact total log-prob and mean per-token log-prob for `smiles_list` given one spectrum."""
    if not smiles_list:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    feats, mzs, ints, lens = pack_spec_tensors([spec_item], device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
        mem, mask, enc_hist, x_last = model.encode_with_history(feats, mzs, ints, lens)

    tok_seqs = []
    valid_idx = []
    for i, smi in enumerate(smiles_list):
        ids = [tok.token_to_id.get(t, tok.unk_idx) for t in tok.tokenize(smi)]
        if 0 < len(ids) <= model.max_smiles_len - 1:
            tok_seqs.append(ids)
            valid_idx.append(i)

    out_lp = np.full(len(smiles_list), -40.0, dtype=np.float32)
    out_mlp = np.full(len(smiles_list), -20.0, dtype=np.float32)
    if not valid_idx:
        return out_lp, out_mlp

    for st in range(0, len(valid_idx), chunk_size):
        sub_seqs = tok_seqs[st : st + chunk_size]
        sub_idx = valid_idx[st : st + chunk_size]
        C = len(sub_seqs)
        max_L = max(len(s) + 1 for s in sub_seqs)
        dec_in = torch.full((C, max_L), tok.pad_idx, dtype=torch.long, device=device)
        tgt = torch.full((C, max_L), tok.pad_idx, dtype=torch.long, device=device)
        lens_t = torch.zeros(C, dtype=torch.float32, device=device)
        for ci, s in enumerate(sub_seqs):
            L = len(s) + 1
            dec_in[ci, 0] = tok.bos_idx
            dec_in[ci, 1:L] = torch.tensor(s, dtype=torch.long, device=device)
            tgt[ci, : L - 1] = torch.tensor(s, dtype=torch.long, device=device)
            tgt[ci, L - 1] = tok.eos_idx
            lens_t[ci] = float(L)

        mem_c = mem.expand(C, -1, -1)
        mask_c = mask.expand(C, -1)
        eh_c = enc_hist.expand(C, -1, -1, -1) if model.use_spec_mem_dca else None
        xl_c = x_last.expand(C, -1, -1) if model.use_spec_mem_dca else None

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            if isinstance(model.smiles_decoder, DCASmilesDecoder):
                logits = model.smiles_decoder(
                    dec_in, mem=mem_c, mem_pad=mask_c,
                    enc_hist=eh_c, enc_x_last=xl_c, encoder_norm=model.encoder_norm,
                )
            else:
                logits = model.smiles_decoder(dec_in, mem=mem_c, mem_pad=mask_c)
        lp_tok = F.log_softmax(logits.float(), dim=-1)
        gathered = lp_tok.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        m_valid = (tgt != tok.pad_idx).float()
        sum_lp = (gathered * m_valid).sum(dim=1).cpu().numpy()
        mean_lp = sum_lp / lens_t.cpu().numpy().clip(min=1.0)
        for ci, orig_i in enumerate(sub_idx):
            out_lp[orig_i] = float(sum_lp[ci])
            out_mlp[orig_i] = float(mean_lp[ci])

    return out_lp, out_mlp


@torch.no_grad()
def evaluate_dataset_with_backbone8(
    ds_name: str,
    bnd: dict,
    model: DCASpectralSmilesTransformer,
    tok: SmilesTokenizer,
    scaler: RobustFeatureScaler,
    device: torch.device,
    amp_dtype: torch.dtype,
    num_samples_per_spec: int = 48,
    num_consensus_samples: int = 16,
    num_merged_samples: int = 24,
    tf_top_k: int = 140,
    gen_batch_size: int = 12,
    prev_v76_voted: Optional[Dict[str, set]] = None,
    extra_cands_by_mol: Optional[Dict[str, Dict[str, Tuple[str, float]]]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    mols = sorted(bnd["pools"].keys(), key=lambda x: str(x))
    spec_by_mol = bnd["spec_by_mol"]
    neutral = bnd["neutral"]
    tkey_map = bnd["tkey"]

    # 1. Prepare all single-spectrum items and merged-spectrum items
    mol_prepped: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]] = {}
    mol_merged: Dict[str, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]] = {}
    flat_spec_tasks: List[Tuple[str, Tuple[np.ndarray, np.ndarray, np.ndarray, int]]] = []
    flat_merged_tasks: List[Tuple[str, Tuple[np.ndarray, np.ndarray, np.ndarray, int]]] = []

    for mk in mols:
        mk_s = str(mk)
        sps = spec_by_mol.get(mk, [])
        prepped = []
        for sp in sps:
            f, m, it, k, _ = prep_single_spec(sp, scaler)
            prepped.append((f, m, it, k))
            flat_spec_tasks.append((mk_s, (f, m, it, k)))
        mol_prepped[mk_s] = prepped
        mer = build_merged_spec_item(sps, scaler)
        mol_merged[mk_s] = mer
        if mer is not None:
            flat_merged_tasks.append((mk_s, mer))

    # 2. Per-spectrum multi-temperature rollouts (`num_samples_per_spec`)
    b8_gen_pools: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)

    def _add_candidate(mk_s: str, raw_s: str, lp: float, vote_w: float = 1.0, is_cons: bool = False, is_mer: bool = False):
        parsed = parse_candidate(raw_s)
        if parsed is None:
            return
        c_smi, ik, mw = parsed
        rec = b8_gen_pools[mk_s].get(ik)
        if rec is None:
            b8_gen_pools[mk_s][ik] = {
                "smiles": c_smi, "mass": float(mw),
                "votes": float(vote_w), "cons_votes": float(vote_w if is_cons else 0.0),
                "mer_votes": float(vote_w if is_mer else 0.0),
                "lps": [float(lp)], "best_lp": float(lp),
            }
        else:
            rec["votes"] += float(vote_w)
            if is_cons:
                rec["cons_votes"] += float(vote_w)
            if is_mer:
                rec["mer_votes"] += float(vote_w)
            rec["lps"].append(float(lp))
            if lp > rec["best_lp"]:
                rec["best_lp"] = float(lp)
                rec["smiles"] = c_smi

    if num_samples_per_spec > 0:
        log(f"[B8 {ds_name}] Generating per-spec rollouts ({len(flat_spec_tasks)} spectra x S={num_samples_per_spec}) ...")
        for st in range(0, len(flat_spec_tasks), gen_batch_size):
            chunk = flat_spec_tasks[st : st + gen_batch_size]
            feats, mzs, ints, lens = pack_spec_tensors([c[1] for c in chunk], device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                gen_ids, gen_lps = model.generate(
                    feats, mzs, ints, lens, max_len=148,
                    num_samples=num_samples_per_spec, multi_temp_schedule=True, return_logprobs=True,
                )
            g_np, lp_np = gen_ids.cpu().numpy(), gen_lps.cpu().numpy()
            for bi, (mk_s, _) in enumerate(chunk):
                for si in range(num_samples_per_spec):
                    _add_candidate(mk_s, tok.decode(g_np[bi, si].tolist()), float(lp_np[bi, si]), vote_w=1.0)

    # 3. Multi-spectrum consensus decoding (`num_consensus_samples`, grouped by M_per_mol)
    if num_consensus_samples > 0:
        by_m: Dict[int, List[str]] = defaultdict(list)
        for mk_s, plist in mol_prepped.items():
            if len(plist) >= 2:
                by_m[len(plist)].append(mk_s)
        log(f"[B8 {ds_name}] Generating multi-spectrum consensus rollouts ({sum(len(v) for v in by_m.values())} multi-spec mols x S={num_consensus_samples}) ...")
        for M, mk_list in sorted(by_m.items()):
            mol_bs = max(1, gen_batch_size // M)
            for st in range(0, len(mk_list), mol_bs):
                sub_mks = mk_list[st : st + mol_bs]
                items = [sp for m_k in sub_mks for sp in mol_prepped[m_k]]
                feats, mzs, ints, lens = pack_spec_tensors(items, device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    cs_ids, cs_lps = model.generate_consensus(
                        feats, mzs, ints, lens, num_samples=num_consensus_samples, max_len=148, M_per_mol=M,
                    )
                c_np, clp_np = cs_ids.cpu().numpy(), cs_lps.cpu().numpy()
                for bi, mk_s in enumerate(sub_mks):
                    for si in range(num_consensus_samples):
                        _add_candidate(mk_s, tok.decode(c_np[bi, si].tolist()), float(clp_np[bi, si]), vote_w=1.0, is_cons=True)

    # 4. Merged-spectrum rollouts (`num_merged_samples`)
    if num_merged_samples > 0 and flat_merged_tasks:
        log(f"[B8 {ds_name}] Generating merged-spectrum rollouts ({len(flat_merged_tasks)} mols x S={num_merged_samples}) ...")
        for st in range(0, len(flat_merged_tasks), gen_batch_size):
            chunk = flat_merged_tasks[st : st + gen_batch_size]
            feats, mzs, ints, lens = pack_spec_tensors([c[1] for c in chunk], device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                gen_ids, gen_lps = model.generate(
                    feats, mzs, ints, lens, max_len=148,
                    num_samples=num_merged_samples, multi_temp_schedule=True, return_logprobs=True,
                )
            g_np, lp_np = gen_ids.cpu().numpy(), gen_lps.cpu().numpy()
            for bi, (mk_s, _) in enumerate(chunk):
                for si in range(num_merged_samples):
                    _add_candidate(mk_s, tok.decode(g_np[bi, si].tolist()), float(lp_np[bi, si]), vote_w=0.5, is_mer=True)

    # 5. Teacher-Forced Cross-Backbone Rescoring on ALL existing pool candidates + ALL new on-mass B8 candidates!
    log(f"[B8 {ds_name}] Teacher-forced cross-rescoring ALL existing pool + new B8 candidates ...")
    records: Dict[str, Dict[str, dict]] = {}
    standalone_mrrs, standalone_hit1s, standalone_hit25s = [], [], []
    n_new_v69 = n_new_v76 = n_gt_v69 = n_gt_v76 = 0
    n_standalone_gt = 0

    for idx_m, mk in enumerate(mols):
        mk_s = str(mk)
        nm = float(neutral.get(mk, 0.0))
        gt_ik = str(tkey_map.get(mk, ""))
        base_pool = bnd["pools"][mk]
        b8_gen = b8_gen_pools.get(mk_s, {})

        # Collect candidates to TF-score: top existing base_pool + all v76 extra (B4/B5/B6) cands + all on-mass B8 generated candidates
        cand_map: Dict[str, Tuple[str, float]] = {}
        # Sort existing base_pool by votes desc so we always score top tf_top_k
        base_sorted = sorted(base_pool.items(), key=lambda kv: float(kv[1].get("votes", 0.0)), reverse=True)[:tf_top_k]
        for ik, e in base_sorted:
            cand_map[str(ik)] = (str(e["smiles"]), float(e.get("mass", 0.0)))
        for ik, (esmi, emw) in (extra_cands_by_mol or {}).get(mk_s, {}).items():
            cand_map.setdefault(str(ik), (str(esmi), float(emw)))
        for ik, rec in b8_gen.items():
            if nm <= 0.0 or abs(rec["mass"] - nm) <= 0.050:
                cand_map.setdefault(str(ik), (rec["smiles"], rec["mass"]))

        cand_iks = list(cand_map.keys())
        cand_smis = [cand_map[ik][0] for ik in cand_iks]

        sp_items = mol_prepped[mk_s]
        if cand_smis and sp_items:
            all_lps = []
            all_mlps = []
            for sp_it in sp_items:
                lp_s, mlp_s = teacher_force_score_for_spec(model, tok, sp_it, cand_smis, device, amp_dtype)
                all_lps.append(lp_s)
                all_mlps.append(mlp_s)
            lps_mat = np.stack(all_lps, axis=0)     # (M, C)
            mlps_mat = np.stack(all_mlps, axis=0)   # (M, C)
            mean_lp = lps_mat.mean(axis=0)
            mean_mlp = mlps_mat.mean(axis=0)
            max_lp = lps_mat.max(axis=0)
            # MoE prob across spectra
            tf_prob_mean = np.exp(np.clip(lps_mat, -40.0, 0.0)).mean(axis=0)

            mer_it = mol_merged[mk_s]
            if mer_it is not None:
                mer_lp, mer_mlp = teacher_force_score_for_spec(model, tok, mer_it, cand_smis, device, amp_dtype)
            else:
                mer_lp, mer_mlp = mean_lp, mean_mlp
        else:
            C = len(cand_iks)
            mean_lp = max_lp = mer_lp = np.full(C, -40.0, dtype=np.float32)
            mean_mlp = mer_mlp = np.full(C, -20.0, dtype=np.float32)
            tf_prob_mean = np.zeros(C, dtype=np.float32)

        prev_v76 = (prev_v76_voted or {}).get(mk_s, set(base_pool.keys()))
        mol_rec: Dict[str, dict] = {}
        for ci, ik in enumerate(cand_iks):
            smi, mw = cand_map[ik]
            g = b8_gen.get(ik)
            vt = float(g["votes"]) if g is not None else 0.0
            is_new = int(ik not in base_pool)
            is_new_76 = int(ik not in prev_v76)
            best_gen_lp = float(g["best_lp"]) if g is not None else -40.0
            if g is not None:
                lps_a = np.asarray(g["lps"], dtype=np.float64)
                m_l = float(lps_a.max())
                lse_lp = m_l + math.log(float(np.exp(lps_a - m_l).sum()))
            else:
                lse_lp = -40.0

            mol_rec[ik] = {
                "smiles": smi,
                "mass": float(mw),
                "b8_votes": vt,
                "b8_cons_votes": float(g["cons_votes"]) if g is not None else 0.0,
                "b8_mer_votes": float(g["mer_votes"]) if g is not None else 0.0,
                "b8_best_lp": best_gen_lp,
                "b8_lse_lp": float(lse_lp),
                "b8_tf_lp": float(mean_lp[ci]),
                "b8_tf_max_lp": float(max_lp[ci]),
                "b8_tf_mlp": float(mean_mlp[ci]),
                "b8_tf_prob": float(tf_prob_mean[ci]),
                "b8_mer_tf_lp": float(mer_lp[ci]),
                "b8_mer_tf_mlp": float(mer_mlp[ci]),
                "is_new": is_new,
                "is_new_vs_v76": is_new_76,
            }
            if is_new and vt > 0.0 and (nm <= 0.0 or abs(mw - nm) <= 0.015):
                n_new_v69 += 1
                if is_new_76:
                    n_new_v76 += 1
                if ik == gt_ik:
                    n_gt_v69 += 1
                    if is_new_76:
                        n_gt_v76 += 1
        records[mk_s] = mol_rec

        # Standalone Backbone-8 MRR / Hit@1 / Hit@25 (using ONLY B8-generated candidates + B8 TF + exact mass prior)
        scored_b8 = []
        for ik, r in mol_rec.items():
            if r["b8_votes"] <= 0.0:
                continue
            dm = abs(r["mass"] - nm) if nm > 0.0 else 0.0
            mass_pen = -0.25 * min(20.0, (dm / 0.0035) ** 2)
            sc = 0.65 * r["b8_tf_lp"] + 0.15 * r["b8_tf_mlp"] * 10.0 + 0.25 * r["b8_mer_tf_lp"] + 0.20 * math.log1p(r["b8_votes"]) + mass_pen
            scored_b8.append((sc, ik))
        scored_b8.sort(key=lambda x: x[0], reverse=True)
        top25 = [ik for _, ik in scored_b8[:25]]
        if gt_ik in top25:
            rk = top25.index(gt_ik) + 1
            standalone_mrrs.append(1.0 / rk)
            standalone_hit1s.append(1.0 if rk == 1 else 0.0)
            standalone_hit25s.append(1.0)
            n_standalone_gt += 1
        else:
            standalone_mrrs.append(0.0)
            standalone_hit1s.append(0.0)
            standalone_hit25s.append(0.0)

        if (idx_m + 1) % 100 == 0 or (idx_m + 1) == len(mols):
            log(f"[B8 {ds_name}] TF-scored {idx_m + 1}/{len(mols)} mols ({time.time() - t0:.1f}s) | standalone MRR={np.mean(standalone_mrrs):.4f} H@25={100*np.mean(standalone_hit25s):.1f}%")

    standalone_stats = {
        "n_molecules": len(mols),
        "standalone_mrr": round(float(np.mean(standalone_mrrs)), 5),
        "standalone_hit1_pct": round(100.0 * float(np.mean(standalone_hit1s)), 2),
        "standalone_hit25_pct": round(100.0 * float(np.mean(standalone_hit25s)), 2),
        "n_standalone_gt": n_standalone_gt,
        "n_new_vs_v69": n_new_v69,
        "n_gt_vs_v69": n_gt_v69,
        "n_new_vs_v76": n_new_v76,
        "n_gt_vs_v76": n_gt_v76,
    }
    log(
        f"[B8 {ds_name}] DONE in {time.time() - t0:.1f}s | standalone MRR={standalone_stats['standalone_mrr']:.5f} "
        f"H@1={standalone_stats['standalone_hit1_pct']}% H@25={standalone_stats['standalone_hit25_pct']}% | "
        f"NEW_VS_V69={n_new_v69:,} (GT={n_gt_v69}) | BRAND_NEW_VS_V76={n_new_v76:,} (GT={n_gt_v76})"
    )
    return {"records": records, "standalone_stats": standalone_stats}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--all450_bundle", default="")
    ap.add_argument("--hard500_bundle", default="")
    ap.add_argument("--dataset_only", choices=["both", "all450", "hard_np500"], default="both")
    ap.add_argument("--v76_extra_json", default="")
    ap.add_argument("--out_pkl", required=True)
    ap.add_argument("--c2ms_v2_swa", default="")
    ap.add_argument("--c2ms_v2_s2", default="")
    ap.add_argument("--c2ms_v3_swa", default="")
    ap.add_argument("--c2ms_v3_s2", default="")
    ap.add_argument("--num_samples", type=int, default=48)
    ap.add_argument("--num_consensus", type=int, default=16)
    ap.add_argument("--num_merged", type=int, default=24)
    ap.add_argument("--gen_batch_size", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(20261126)
    np.random.seed(20261126)
    torch.manual_seed(20261126)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16

    model, tok, scaler, ck = load_backbone8_checkpoint(Path(args.ckpt), device)
    log(f"[B8 Eval] Loaded {args.ckpt} on {device} (amp={amp_dtype}, dataset_only={args.dataset_only})")

    def _load_pkl_auto(path_str: str):
        with open(path_str, "rb") as f:
            magic = f.read(2)
        if magic == b"\x1f\x8b":
            with gzip.open(path_str, "rb") as f:
                return pickle.load(f)
        with open(path_str, "rb") as f:
            return pickle.load(f)

    def _load_json_auto(path_str: str):
        with open(path_str, "rb") as f:
            magic = f.read(2)
        if magic == b"\x1f\x8b":
            with gzip.open(path_str, "rt", encoding="utf-8") as f:
                return json.load(f)
        with open(path_str, "rt", encoding="utf-8") as f:
            return json.load(f)

    v76_extra_all: Dict[str, Any] = {}
    if args.v76_extra_json and Path(args.v76_extra_json).exists():
        v76_extra_all = _load_json_auto(args.v76_extra_json)
        log(f"[B8 Eval] Loaded v76 extra candidates from {args.v76_extra_json}")

    bundles = {}
    if args.dataset_only in ("both", "all450"):
        bundles["all450"] = _load_pkl_auto(args.all450_bundle)
    if args.dataset_only in ("both", "hard_np500"):
        bundles["hard_np500"] = _load_pkl_auto(args.hard500_bundle)

    out: Dict[str, Any] = {"ckpt": str(args.ckpt), "meta": ck.get("meta", {})}
    for ds_name, bnd in bundles.items():
        ds_ex = v76_extra_all.get(ds_name, {})
        prev_v76_voted = {str(mk): set(v) for mk, v in ds_ex.get("v76_voted", {}).items()} if ds_ex else None
        extra_cands = {
            str(mk): {str(ik): (str(v[0]), float(v[1])) for ik, v in d.items()}
            for mk, d in ds_ex.get("extra_cands", {}).items()
        } if ds_ex else None
        res = evaluate_dataset_with_backbone8(
            ds_name, bnd, model, tok, scaler, device, amp_dtype,
            num_samples_per_spec=args.num_samples,
            num_consensus_samples=args.num_consensus,
            num_merged_samples=args.num_merged,
            gen_batch_size=args.gen_batch_size,
            prev_v76_voted=prev_v76_voted,
            extra_cands_by_mol=extra_cands,
        )
        # Optional C2MS-v2 & C2MS-v3 forward physics scoring on all new on-mass B8 candidates
        need_c2ms: Dict[Any, Dict[str, dict]] = {}
        for mk in bnd["pools"]:
            mk_s = str(mk)
            nm = float(bnd["neutral"].get(mk, 0.0))
            for ik, r in res["records"].get(mk_s, {}).items():
                if r["is_new"] and r["b8_votes"] > 0.0 and (nm <= 0.0 or abs(r["mass"] - nm) <= 0.015):
                    need_c2ms.setdefault(mk, {})[ik] = {
                        "smiles": r["smiles"], "mass": r["mass"], "votes": max(r["b8_votes"], 1.0),
                        "is_repaired": False, "unc_gate": 1.0,
                    }
        if need_c2ms and (args.c2ms_v2_swa or args.c2ms_v3_swa):
            from c2ms_linegraph import C2MSConfig, DualLineGraphC2MSNet, score_pools_with_c2ms
            from c2ms_v3_physics import load_c2ms_v3_checkpoint, score_pools_with_c2ms_v3

            def _load_v2(p_str: str):
                c2_ck = torch.load(p_str, map_location="cpu", weights_only=False)
                cfg_d = c2_ck.get("cfg", c2_ck.get("c2ms_config", {}))
                c2_m = DualLineGraphC2MSNet(C2MSConfig(**cfg_d)).to(device)
                c2_m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in c2_ck["state_dict"].items()}, strict=True)
                c2_m.eval()
                return c2_m

            gcache_v2: Dict[str, Any] = {}
            for pfx, p_str in [("v2_swa", args.c2ms_v2_swa), ("v2_s2", args.c2ms_v2_s2)]:
                if p_str and Path(p_str).exists():
                    c2_net = _load_v2(p_str)
                    score_pools_with_c2ms(c2_net, need_c2ms, bnd["spec_by_mol"], device=device, batch_size=128, graph_cache=gcache_v2)
                    for mk, sp_p in need_c2ms.items():
                        mk_s = str(mk)
                        for ik_s, e_new in sp_p.items():
                            res["records"][mk_s][ik_s][f"{pfx}_combo"] = float(e_new.get("c2ms_combo", 0.0))
                            res["records"][mk_s][ik_s][f"{pfx}_sub"] = float(e_new.get("c2ms_sub", 0.0))
                            res["records"][mk_s][ik_s][f"{pfx}_cos"] = float(e_new.get("c2ms_cos", 0.0))
                            res["records"][mk_s][ik_s][f"{pfx}_prec"] = float(e_new.get("c2ms_prec", 0.7))
                            if pfx == "v2_swa":
                                res["records"][mk_s][ik_s]["c2ms_formula"] = str(e_new.get("c2ms_formula", ""))
                    del c2_net
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

            gcache_v3: Dict[str, Any] = {}
            for pfx, p_str in [("c2ms_v3_swa", args.c2ms_v3_swa), ("c2ms_v3_s2", args.c2ms_v3_s2)]:
                if p_str and Path(p_str).exists():
                    v3_net = load_c2ms_v3_checkpoint(Path(p_str), device)
                    score_pools_with_c2ms_v3(
                        v3_net, need_c2ms, bnd["spec_by_mol"], device=device, batch_size=128,
                        graph_cache=gcache_v3, neutral_by_mol=bnd["neutral"], prefix=pfx,
                    )
                    for mk, sp_p in need_c2ms.items():
                        mk_s = str(mk)
                        for ik_s, e_new in sp_p.items():
                            for suf in ("combo", "full", "sub", "cos", "prec"):
                                res["records"][mk_s][ik_s][f"{pfx}_{suf}"] = float(e_new.get(f"{pfx}_{suf}", 0.0))
                    del v3_net
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

        out[ds_name] = res

    out["wall_sec"] = round(time.time() - t0, 1)
    out_p = Path(args.out_pkl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_p, "wb", compresslevel=5) as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    log(f"SAVED {out_p} ({out_p.stat().st_size / 1e6:.2f} MB) in {out['wall_sec']:.1f}s!")


if __name__ == "__main__":
    main()
