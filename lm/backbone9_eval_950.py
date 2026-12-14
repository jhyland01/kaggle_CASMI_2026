"""Zero-Leakage 950-Molecule 5-Root Marginalized Pure-TF & Rollout Evaluator for Backbone-9 (12L DCA-MultiRoot).

For each spectrum S and candidate molecule G:
  1. Encodes spectrum S ONCE through Backbone-9's 12L DCA encoder (`encode_with_history`) and
     precomputes `DCA-SpecMem` (K_d, V_d) ONCE (`_resolve_mem_kvs`).
  2. Generates up to `K = 5` deterministic, permutation-invariant SMILES rootings of G:
     `[Canonical, Murcko-Core-Hub, Cleavage-Anchor, Peripheral-Leaf, Mid-Hetero/Ring]`.
  3. Teacher-forces ALL unique rootings in batched passes and computes:
       - `b9_canon_tf_lp`, `b9_canon_tf_mlp` (Root 0 Canonical)
       - `b9_mr5_tf_lp`, `b9_mr5_tf_mlp` (Mean across all K<=5 deterministic roots — Multi-Root Marginalized!)
       - `b9_mr5_lse_lp` (Log-Mean-Exp across roots — exact variational lower bound on log p(G|S)!)
       - `b9_mer_mr5_tf_lp`, `b9_mer_mr5_tf_mlp` (Merged-spectrum 5-root marginalized likelihood!)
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

from rdkit import RDLogger
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backbone8_eval_950 import (  # noqa: E402
    build_merged_spec_item,
    load_backbone8_checkpoint,
    log,
    pack_spec_tensors,
    prep_single_spec,
)
from backbone8_isodpo_train import decode_multi_candidate_dca, sequence_logprobs_from_logits  # noqa: E402
from backbone9_multiroot_train import deterministic_multiroot_smiles  # noqa: E402
from dca_residual import DCASpectralSmilesTransformer  # noqa: E402
from s2s_train import RobustFeatureScaler, SmilesTokenizer  # noqa: E402

RDLogger.DisableLog("rdApp.*")

_ROOT_CACHE: Dict[str, List[str]] = {}


def get_cached_roots(smi: str, max_roots: int = 5) -> List[str]:
    r = _ROOT_CACHE.get(smi)
    if r is None:
        r = deterministic_multiroot_smiles(smi, max_roots=max_roots)
        _ROOT_CACHE[smi] = r
    return r


@torch.no_grad()
def teacher_force_multiroot_for_spec(
    model: DCASpectralSmilesTransformer,
    tok: SmilesTokenizer,
    spec_item: Tuple[np.ndarray, np.ndarray, np.ndarray, int],
    smiles_list: List[str],
    device: torch.device,
    amp_dtype: torch.dtype,
    max_roots: int = 5,
    chunk_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode spectrum ONCE and score all `K <= max_roots` deterministic rootings for every candidate.

    Returns 5 arrays of shape `(len(smiles_list),)`:
      `(canon_lp, canon_mlp, mr_mean_lp, mr_mean_mlp, mr_lse_lp)`
    """
    C = len(smiles_list)
    if C == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z, z, z

    feats, mzs, ints, lens = pack_spec_tensors([spec_item], device)
    use_amp = (device.type in ("cuda", "mps")) and (amp_dtype != torch.float32)
    with torch.amp.autocast(device.type if use_amp else "cpu", enabled=use_amp, dtype=amp_dtype):
        mem, mask, enc_hist, x_last = model.encode_with_history(feats, mzs, ints, lens)

    # Flatten all (cand_idx, root_idx, tok_ids)
    flat_seqs: List[List[int]] = []
    flat_meta: List[Tuple[int, int]] = []
    for ci, smi in enumerate(smiles_list):
        roots = get_cached_roots(smi, max_roots=max_roots)
        for ri, rs in enumerate(roots):
            ids = [tok.token_to_id.get(t, tok.unk_idx) for t in tok.tokenize(rs)]
            if 0 < len(ids) <= model.max_smiles_len - 1:
                flat_seqs.append(ids)
                flat_meta.append((ci, ri))

    canon_lp = np.full(C, -40.0, dtype=np.float32)
    canon_mlp = np.full(C, -20.0, dtype=np.float32)
    mr_lps_by_c: List[List[float]] = [[] for _ in range(C)]
    mr_mlps_by_c: List[List[float]] = [[] for _ in range(C)]

    for st in range(0, len(flat_seqs), chunk_size):
        sub_seqs = flat_seqs[st : st + chunk_size]
        sub_meta = flat_meta[st : st + chunk_size]
        N = len(sub_seqs)
        max_L = max(len(s) + 1 for s in sub_seqs)
        dec_in = torch.full((N, max_L), tok.pad_idx, dtype=torch.long, device=device)
        tgt = torch.full((N, max_L), tok.pad_idx, dtype=torch.long, device=device)
        for j, s in enumerate(sub_seqs):
            L = len(s) + 1
            dec_in[j, 0] = tok.bos_idx
            dec_in[j, 1:L] = torch.tensor(s, dtype=torch.long, device=device)
            tgt[j, : L - 1] = torch.tensor(s, dtype=torch.long, device=device)
            tgt[j, L - 1] = tok.eos_idx

        with torch.amp.autocast(device.type if use_amp else "cpu", enabled=use_amp, dtype=amp_dtype):
            logits = decode_multi_candidate_dca(model, mem, mask, enc_hist, x_last, dec_in, n_cands_per_spec=N)
        sum_lp, mean_lp, _ = sequence_logprobs_from_logits(logits, tgt, tok.pad_idx)
        slp_np = sum_lp.cpu().numpy()
        mlp_np = mean_lp.cpu().numpy()
        for j, (ci, ri) in enumerate(sub_meta):
            sv, mv = float(slp_np[j]), float(mlp_np[j])
            if ri == 0:
                canon_lp[ci] = sv
                canon_mlp[ci] = mv
            mr_lps_by_c[ci].append(sv)
            mr_mlps_by_c[ci].append(mv)

    mr_mean_lp = np.full(C, -40.0, dtype=np.float32)
    mr_mean_mlp = np.full(C, -20.0, dtype=np.float32)
    mr_lse_lp = np.full(C, -40.0, dtype=np.float32)
    for ci in range(C):
        if mr_lps_by_c[ci]:
            arr = np.asarray(mr_lps_by_c[ci], dtype=np.float64)
            mr_mean_lp[ci] = float(arr.mean())
            mr_mean_mlp[ci] = float(np.mean(mr_mlps_by_c[ci]))
            mx = float(arr.max())
            mr_lse_lp[ci] = float(mx + math.log(float(np.exp(arr - mx).mean())))
    return canon_lp, canon_mlp, mr_mean_lp, mr_mean_mlp, mr_lse_lp


@torch.no_grad()
def eval_dataset_multiroot(
    ds_name: str,
    bnd: dict,
    model: DCASpectralSmilesTransformer,
    tok: SmilesTokenizer,
    scaler: RobustFeatureScaler,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_roots: int = 5,
    tf_top_k: int = 120,
    chunk_size: int = 64,
    extra_cands_by_mol: Optional[Dict[str, Dict[str, Tuple[str, float]]]] = None,
    only_cands_by_mol: Optional[Dict[str, Dict[str, Tuple[str, float]]]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    mols = sorted(bnd["pools"].keys(), key=lambda x: str(x))
    spec_by_mol = bnd["spec_by_mol"]
    records: Dict[str, Dict[str, dict]] = {}

    for idx_m, mk in enumerate(mols):
        mk_s = str(mk)
        sps = spec_by_mol.get(mk, [])
        sp_items = [prep_single_spec(sp, scaler)[:4] for sp in sps]
        mer_it = build_merged_spec_item(sps, scaler)

        if only_cands_by_mol is not None and mk_s in only_cands_by_mol:
            cand_map = {str(ik): (str(v[0]), float(v[1])) for ik, v in only_cands_by_mol[mk_s].items()}
        else:
            base_pool = bnd["pools"][mk]
            cand_map = {}
            for ik, e in sorted(base_pool.items(), key=lambda kv: float(kv[1].get("votes", 0.0)), reverse=True)[:tf_top_k]:
                cand_map[str(ik)] = (str(e["smiles"]), float(e.get("mass", 0.0)))
            for ik, (esmi, emw) in (extra_cands_by_mol or {}).get(mk_s, {}).items():
                cand_map.setdefault(str(ik), (str(esmi), float(emw)))

        cand_iks = list(cand_map.keys())
        cand_smis = [cand_map[ik][0] for ik in cand_iks]
        if cand_smis and sp_items:
            c_lps, c_mlps, mr_lps, mr_mlps, lse_lps = [], [], [], [], []
            for sp_it in sp_items:
                a, b, c, d, e = teacher_force_multiroot_for_spec(model, tok, sp_it, cand_smis, device, amp_dtype, max_roots=max_roots, chunk_size=chunk_size)
                c_lps.append(a); c_mlps.append(b); mr_lps.append(c); mr_mlps.append(d); lse_lps.append(e)
            c_lp = np.mean(c_lps, axis=0)
            c_mlp = np.mean(c_mlps, axis=0)
            mr_lp = np.mean(mr_lps, axis=0)
            mr_mlp = np.mean(mr_mlps, axis=0)
            lse_lp = np.mean(lse_lps, axis=0)
            if mer_it is not None:
                mc_lp, _, mmr_lp, mmr_mlp, mlse_lp = teacher_force_multiroot_for_spec(model, tok, mer_it, cand_smis, device, amp_dtype, max_roots=max_roots, chunk_size=chunk_size)
            else:
                mc_lp, mmr_lp, mmr_mlp, mlse_lp = c_lp, mr_lp, mr_mlp, lse_lp
        else:
            C = len(cand_iks)
            c_lp = mr_lp = lse_lp = mc_lp = mmr_lp = mlse_lp = np.full(C, -40.0, dtype=np.float32)
            c_mlp = mr_mlp = mmr_mlp = np.full(C, -20.0, dtype=np.float32)

        records[mk_s] = {
            ik: {
                "smiles": cand_map[ik][0],
                "mass": float(cand_map[ik][1]),
                "b9_canon_tf_lp": float(c_lp[ci]),
                "b9_canon_tf_mlp": float(c_mlp[ci]),
                "b9_mr5_tf_lp": float(mr_lp[ci]),
                "b9_mr5_tf_mlp": float(mr_mlp[ci]),
                "b9_mr5_lse_lp": float(lse_lp[ci]),
                "b9_mer_canon_tf_lp": float(mc_lp[ci]),
                "b9_mer_mr5_tf_lp": float(mmr_lp[ci]),
                "b9_mer_mr5_tf_mlp": float(mmr_mlp[ci]),
                "b9_mer_mr5_lse_lp": float(mlse_lp[ci]),
            }
            for ci, ik in enumerate(cand_iks)
        }
        if device.type == "mps" and ((idx_m + 1) % 10 == 0):
            torch.mps.empty_cache()
        if (idx_m + 1) % 100 == 0 or (idx_m + 1) == len(mols):
            log(f"[B9 {ds_name}] 5-Root TF-scored {idx_m + 1}/{len(mols)} mols in {time.time() - t0:.1f}s")

    return {"records": records, "wall_sec": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--all450_bundle", default="")
    ap.add_argument("--hard500_bundle", default="")
    ap.add_argument("--dataset_only", choices=["both", "all450", "hard_np500"], default="both")
    ap.add_argument("--v76_extra_json", default="")
    ap.add_argument("--only_cands_json", default="", help="Optional exact candidate map per split (e.g. upstream Top-25 rk0) to avoid scoring unused rank #26..#120")
    ap.add_argument("--max_roots", type=int, default=5)
    ap.add_argument("--chunk_size", type=int, default=64)
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--out_pkl", required=True)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(20261128)
    np.random.seed(20261128)
    torch.manual_seed(20261128)
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    if args.no_amp or device.type == "cpu":
        amp_dtype = torch.float32
    elif device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16
    log(f"[B9 Eval] device={device} amp_dtype={amp_dtype}")
    if device.type == "mps":
        model, tok, scaler, ck = load_backbone8_checkpoint(Path(args.ckpt), torch.device("cpu"))
        for mod in model.modules():
            for bn, b in list(mod._buffers.items()):
                if b is not None and b.dtype == torch.float64:
                    mod._buffers[bn] = b.float()
        model = model.to(device).eval()
    else:
        model, tok, scaler, ck = load_backbone8_checkpoint(Path(args.ckpt), device)

    def _load_auto(p_str: str, is_json: bool = False):
        with open(p_str, "rb") as f:
            gz = (f.read(2) == b"\x1f\x8b")
        if is_json:
            return json.load(gzip.open(p_str, "rt", encoding="utf-8") if gz else open(p_str, "rt", encoding="utf-8"))
        return pickle.load(gzip.open(p_str, "rb") if gz else open(p_str, "rb"))

    v76_ex = _load_auto(args.v76_extra_json, is_json=True) if (args.v76_extra_json and Path(args.v76_extra_json).exists()) else {}
    only_c_all = _load_auto(args.only_cands_json, is_json=True) if (args.only_cands_json and Path(args.only_cands_json).exists()) else {}
    out: Dict[str, Any] = {"ckpt": str(args.ckpt), "meta": ck.get("meta", {}), "max_roots": args.max_roots}
    for ds_name, p_str in [("all450", args.all450_bundle), ("hard_np500", args.hard500_bundle)]:
        if args.dataset_only not in ("both", ds_name):
            continue
        bnd = _load_auto(p_str, is_json=False)
        ds_ex = v76_ex.get(ds_name, {})
        extra_c = {str(mk): {str(ik): (str(v[0]), float(v[1])) for ik, v in d.items()} for mk, d in ds_ex.get("extra_cands", {}).items()} if ds_ex else None
        only_c = only_c_all.get(ds_name) if only_c_all else None
        out[ds_name] = eval_dataset_multiroot(ds_name, bnd, model, tok, scaler, device, amp_dtype, max_roots=args.max_roots, chunk_size=args.chunk_size, extra_cands_by_mol=extra_c, only_cands_by_mol=only_c)

    out["wall_sec"] = round(time.time() - t0, 1)
    out_p = Path(args.out_pkl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_p, "wb", compresslevel=5) as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    log(f"SAVED {out_p} ({out_p.stat().st_size / 1e6:.2f} MB) in {out['wall_sec']:.1f}s!")


if __name__ == "__main__":
    main()
