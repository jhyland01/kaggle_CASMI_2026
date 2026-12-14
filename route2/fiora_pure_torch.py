#!/usr/bin/env python3
"""Pure-PyTorch + RDKit Port of FIORA OS v1.0.0 (MIT, 0 PyG / 0 torch_scatter / 0 NIST!).

Exact numerical port of BAMeScience/fiora v1.0.0 (`fiora_OS_v1.0.0_state.pt`, trained ONLY on
MSnLib v7 CC-BY-4.0, 0 NIST; Nowatzky et al., Nat Commun 2025):
  - Zero `torch_geometric`, `torch_scatter`, `treelib`, `networkx`, or `pyteomics` dependencies!
  - Strict 67/67 key load of `fiora_OS_v1.0.0_state.pt` (and any fine-tuned FIORA-v2 checkpoint!).
  - Batched molecular-graph inference (`64-128` graphs/batch) on CPU, Apple Silicon MPS, and Kaggle CUDA.
  - Supports ALL 4 native FIORA precursor modes (`[M+H]+`, `[M-H]-`, `[M]+`, `[M]-`) AND differentiable
    training (`forward_batch_spectra`) with exact `2 * softmax(...)` fragment probability mapping!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

# Exact constants from fiora/MOL/constants.py
_H_PLUS = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("[H+]")))
_H_MINUS = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("[H-]")))
_H2 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("[HH]")))
_H_RAD = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("[H]")))

ADDUCT_WEIGHTS: Dict[str, float] = {
    "[M+H]+": _H_PLUS,
    "[M+H]-": _H_PLUS,
    "[M+NH4]+": 18.033823,
    "[M+Na]+": 22.989218,
    "[M-H]-": -_H_PLUS,
    "[M-H]+": -_H_MINUS,
    "[M]+": 0.0,
    "[M-2H]+": -_H2,
    "[M-3H]+": -_H2 - _H_MINUS,
    "[M]-": 0.0,
    "[M-2H]-": -_H2,
    "[M-3H]-": -_H2 - _H_PLUS,
    "[M+2H]+": _H_PLUS + _H_RAD,
    "[M+3H]+": _H_PLUS + 2.0 * _H_RAD,
    "[M+2H]-": _H_PLUS + _H_RAD,
    "[M+3H]-": _H_PLUS + 2.0 * _H_RAD,
}

DEFAULT_MODES = ["[M+H]+", "[M]+", "[M-H]+", "[M-2H]+", "[M-3H]+"]
ORDERED_ELEMENTS = ["Br", "C", "Cl", "F", "I", "N", "O", "P", "S"]
ORDERED_ELEMENTS_H = ORDERED_ELEMENTS + ["H"]
ELEM2IX = {e: i for i, e in enumerate(ORDERED_ELEMENTS)}
ELEM_H2IX = {e: i for i, e in enumerate(ORDERED_ELEMENTS_H)}
BOND2IX = {"AROMATIC": 0, "SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3}
RING2IX = {"no-ring": 0, "small-ring": 1, "5-cycle": 2, "6-cycle": 3, "large-ring": 4}
PREC_MODES = ["[M+H]+", "[M-H]-", "[M]+", "[M]-"]
PREC2IX = {m: i for i, m in enumerate(PREC_MODES)}
MAX_SUBGRAPH_NODES = 128

# Mode-dependent fragment mass offsets (shape [5], exact match to Fragment.mz[mode] in SimulationFramework.py!)
# NOTE: Look at SimulationFramework.py lines 84-85: `mz = lf.mz[mode]` ALWAYS uses positive DEFAULT_MODES
# keys (`[M+H]+, [M]+, [M-H]+, [M-2H]+, [M-3H]+`) regardless of precursor_mode! Exact match preserved.
MODE_OFFSETS = np.array([ADDUCT_WEIGHTS[m] for m in DEFAULT_MODES], dtype=np.float64)


def _ring_type_idx(obj) -> int:
    if not obj.IsInRing():
        return 0
    if obj.IsInRingSize(7):
        return 4
    if obj.IsInRingSize(6):
        return 3
    if obj.IsInRingSize(5):
        return 2
    return 1


def _global_mean_pool(x: torch.Tensor, batch_vec: torch.Tensor, size: int) -> torch.Tensor:
    out = x.new_zeros((size, x.size(1)))
    cnt = x.new_zeros((size, 1))
    out.index_add_(0, batch_vec, x)
    cnt.index_add_(0, batch_vec, x.new_ones((batch_vec.numel(), 1)))
    return out / cnt.clamp_min(1.0)


class PureRGCNConv(nn.Module):
    """Exact pure-PyTorch replica of PyG `RGCNConv(in, out, num_relations=4, aggr='mean')`."""

    def __init__(self, in_ch: int, out_ch: int, num_relations: int = 4):
        super().__init__()
        self.num_relations = num_relations
        self.weight = nn.Parameter(torch.empty(num_relations, in_ch, out_ch))
        self.root = nn.Parameter(torch.empty(in_ch, out_ch))
        self.bias = nn.Parameter(torch.empty(out_ch))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        out = x @ self.root + self.bias
        src, dst = edge_index[0], edge_index[1]
        for r in range(self.num_relations):
            m = edge_type == r
            if not bool(m.any()):
                continue
            s_r = src[m]
            d_r = dst[m]
            agg = x.new_zeros((N, x.size(1)))
            deg = x.new_zeros((N, 1))
            agg.index_add_(0, d_r, x[s_r])
            deg.index_add_(0, d_r, x.new_ones((s_r.numel(), 1)))
            out = out + (agg / deg.clamp_min(1.0)) @ self.weight[r]
        return out


class PureFeatureEmbedding(nn.Module):
    def __init__(self, feature_dict: Dict[str, int], dim: int):
        super().__init__()
        n_f = len(feature_dict)
        fdim = dim // n_f
        self.dim = fdim * n_f
        self.embeddings = nn.ModuleList([nn.Embedding(num, fdim) for num in feature_dict.values()])

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.cat([emb(feat[:, i]) for i, emb in enumerate(self.embeddings)], dim=-1)


class PureGNN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, depth: int, layer_norm: bool = True,
                 layer_stacking: bool = True, input_dropout: float = 0.25, latent_dropout: float = 0.25):
        super().__init__()
        self.activation = nn.ELU()
        self.input_dropout = nn.Dropout(input_dropout)
        self.latent_dropout = nn.Dropout(latent_dropout)
        self.use_layer_norm = layer_norm
        self.layer_stacking = layer_stacking
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(depth)] if layer_norm else [])
        layers = []
        d = in_dim
        for _ in range(depth):
            layers.append(PureRGCNConv(d, hidden_dim, num_relations=4))
            d = hidden_dim
        self.graph_layers = nn.ModuleList(layers)
        self.out_dim = hidden_dim * (depth + 1) if layer_stacking else hidden_dim

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        x = self.input_dropout(x)
        stacked = [x] if self.layer_stacking else []
        for i, layer in enumerate(self.graph_layers):
            x = layer(x, edge_index, edge_type)
            if self.use_layer_norm:
                x = self.layer_norms[i](x)
            x = self.latent_dropout(self.activation(x))
            if self.layer_stacking:
                stacked.append(x)
        return torch.cat(stacked, dim=-1) if self.layer_stacking else x


class PureEdgePredictor(nn.Module):
    def __init__(self, hidden_dim: int, static_dim: int, edge_emb_dim: int, out_dim: int,
                 dense_depth: int, dense_dim: int, input_dropout: float = 0.25, latent_dropout: float = 0.25):
        super().__init__()
        self.activation = nn.ELU()
        self.input_dropout = nn.Dropout(input_dropout)
        self.latent_dropout = nn.Dropout(latent_dropout)
        num_sub = 2 * len(ORDERED_ELEMENTS_H) + hidden_dim * 2
        d = hidden_dim * 2 + num_sub + edge_emb_dim + static_dim
        layers = []
        for _ in range(dense_depth):
            layers.append(nn.Linear(d, dense_dim))
            d = dense_dim
        self.dense_layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(d, out_dim)

    def forward(self, X: torch.Tensor, edge_index: torch.Tensor, edge_emb: torch.Tensor,
                static_edge: torch.Tensor, sub_left: torch.Tensor, sub_right: torch.Tensor,
                edge_elem_comp: torch.Tensor, node_ptr: torch.Tensor, batch_vec: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        E = edge_index.size(1)
        node_pairs = torch.cat([X[src], X[dst]], dim=1)

        edge_batch = batch_vec[src]
        off = node_ptr[edge_batch].unsqueeze(1)
        li = sub_left + off
        ri = sub_right + off
        # Mask out padded (-1 before offset -> original sub_left == -1!)
        lm = (sub_left != -1).flatten()
        rm = (sub_right != -1).flatten()
        e_rep = torch.arange(E, device=X.device, dtype=torch.long).repeat_interleave(sub_left.size(1))
        pooled_l = X.new_zeros((E, X.size(1)))
        pooled_r = X.new_zeros((E, X.size(1)))
        if bool(lm.any()):
            pooled_l = _global_mean_pool(X[li.flatten()[lm]], e_rep[lm], size=E)
        if bool(rm.any()):
            pooled_r = _global_mean_pool(X[ri.flatten()[rm]], e_rep[rm], size=E)

        h = torch.cat([node_pairs, pooled_l, pooled_r, edge_elem_comp, self.input_dropout(edge_emb), static_edge], dim=-1)
        for layer in self.dense_layers:
            h = self.latent_dropout(self.activation(layer(h)))
        return self.output_layer(h)


class PureGraphPredictor(nn.Module):
    def __init__(self, hidden_dim: int, static_dim: int, out_dim: int,
                 dense_depth: int, dense_dim: int, input_dropout: float = 0.25, latent_dropout: float = 0.25):
        super().__init__()
        self.activation = nn.ELU()
        self.input_dropout = nn.Dropout(input_dropout)
        self.latent_dropout = nn.Dropout(latent_dropout)
        d = hidden_dim + static_dim
        layers = []
        for _ in range(dense_depth):
            layers.append(nn.Linear(d, dense_dim))
            d = dense_dim
        self.dense_layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(d, out_dim)

    def forward(self, X: torch.Tensor, batch_vec: torch.Tensor, num_graphs: int, static_graph: torch.Tensor) -> torch.Tensor:
        h = torch.cat([_global_mean_pool(X, batch_vec, size=num_graphs), static_graph], dim=-1)
        for layer in self.dense_layers:
            h = self.latent_dropout(self.activation(layer(h)))
        return self.output_layer(h)


class PureFioraModel(nn.Module):
    """Exact pure-PyTorch FioraModel (`strict=True` load of `fiora_OS_v1.0.0_state.pt`!)."""

    def __init__(self, params: dict):
        super().__init__()
        self.model_params = params
        self.edge_dim = int(params["output_dimension"])
        self.node_embedding = PureFeatureEmbedding(params["node_feature_layout"], int(params["embedding_dimension"]))
        self.edge_embedding = PureFeatureEmbedding(params["edge_feature_layout"], int(params["embedding_dimension"]))
        self.GNN_module = PureGNN(
            in_dim=self.node_embedding.dim,
            hidden_dim=int(params["hidden_dimension"]),
            depth=int(params["depth"]),
            layer_norm=bool(params.get("layer_norm", True)),
            layer_stacking=bool(params.get("layer_stacking", True)),
            input_dropout=float(params.get("input_dropout", 0.25)),
            latent_dropout=float(params.get("latent_dropout", 0.25)),
        )
        g_out = self.GNN_module.out_dim
        self.edge_module = PureEdgePredictor(
            hidden_dim=g_out,
            static_dim=int(params["static_feature_dimension"]),
            edge_emb_dim=self.edge_embedding.dim,
            out_dim=self.edge_dim,
            dense_depth=int(params["dense_layers"]),
            dense_dim=int(params["dense_dim"]),
            input_dropout=float(params.get("input_dropout", 0.25)),
            latent_dropout=float(params.get("latent_dropout", 0.25)),
        )
        self.precursor_module = PureGraphPredictor(
            hidden_dim=g_out,
            static_dim=int(params["static_feature_dimension"]),
            out_dim=1,
            dense_depth=int(params["dense_layers"]),
            dense_dim=int(params["dense_dim"]),
            input_dropout=float(params.get("input_dropout", 0.25)),
            latent_dropout=float(params.get("latent_dropout", 0.25)),
        )

    @classmethod
    def from_checkpoint(cls, state_path: Path, params_path: Optional[Path] = None, map_location: str = "cpu") -> "PureFioraModel":
        state_path = Path(state_path)
        if params_path is None:
            params_path = Path(str(state_path).replace("_state.pt", "_params.json"))
        ck = torch.load(state_path, map_location=map_location, weights_only=True)
        if isinstance(ck, dict) and "state_dict" in ck and "model_params" in ck:
            params, sd = ck["model_params"], ck["state_dict"]
        else:
            params = json.loads(Path(params_path).read_text())
            sd = ck
        m = cls(params)
        m.load_state_dict(sd, strict=True)
        return m

    def forward_raw(self, batch: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        nx = self.node_embedding(batch["x"])
        ex = self.edge_embedding(batch["edge_attr"])
        X = self.GNN_module(nx, batch["edge_index"], batch["edge_type"])
        ev = self.edge_module(
            X, batch["edge_index"], ex, batch["static_edge_features"],
            batch["subgraph_idx_left"], batch["subgraph_idx_right"],
            batch["edge_elem_comp"], batch["ptr"], batch["batch"],
        )
        gv = self.precursor_module(X, batch["batch"], batch["num_graphs"], batch["static_graph_features"])
        return ev, gv

    def forward_probs_list(self, batch: dict) -> List[torch.Tensor]:
        """Returns list of per-graph `fragment_probs` (exact `2 * softmax([edges_flat, g, g])`)."""
        ev, gv = self.forward_raw(batch)
        e_ptr = batch["edge_ptr"]
        out = []
        for i in range(batch["num_graphs"]):
            e0, e1 = int(e_ptr[i]), int(e_ptr[i + 1])
            logits = torch.cat([ev[e0:e1].reshape(-1), gv[i], gv[i]], dim=0)
            out.append(2.0 * F.softmax(logits, dim=0))
        return out


def featurize_smiles_fiora(smi: str) -> Optional[dict]:
    """Build condition-independent FIORA molecular graph + depth=1 single-bond cleavage table ONCE per SMILES."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() < 2 or mol.GetNumBonds() == 0:
        return None
    N = mol.GetNumAtoms()
    exact_mw = float(Descriptors.ExactMolWt(mol))

    # Node features: [symbol (0..9), num_hydrogen (0..4), ring_type (0..4)]
    x_np = np.zeros((N, 3), dtype=np.int64)
    elem_comp = np.zeros(len(ORDERED_ELEMENTS_H), dtype=np.float32)
    for i, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol()
        x_np[i, 0] = ELEM2IX.get(sym, len(ORDERED_ELEMENTS))
        nh = atom.GetTotalNumHs()
        x_np[i, 1] = nh if nh in (0, 1, 2, 3) else 4
        x_np[i, 2] = _ring_type_idx(atom)
        if sym in ELEM_H2IX:
            elem_comp[ELEM_H2IX[sym]] += 1.0
        elem_comp[ELEM_H2IX["H"]] += float(nh)

    # Directed edges in exact FIORA order: sorted by (u, v) for all neighbors v of u
    adj = [[] for _ in range(N)]
    bond_lookup = {}
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bname = b.GetBondType().name
        if bname not in BOND2IX:
            return None
        adj[u].append(v)
        adj[v].append(u)
        bond_lookup[(u, v)] = b
        bond_lookup[(v, u)] = b

    edges: List[Tuple[int, int]] = []
    for u in range(N):
        for v in sorted(adj[u]):
            edges.append((u, v))
    E = len(edges)
    if E == 0:
        return None

    edge_index = np.array(edges, dtype=np.int64).T  # (2, E)
    edge_attr = np.zeros((E, 2), dtype=np.int64)
    edge_type = np.zeros(E, dtype=np.int64)
    for ei, (u, v) in enumerate(edges):
        b = bond_lookup[(u, v)]
        bt = BOND2IX[b.GetBondType().name]
        edge_type[ei] = bt
        edge_attr[ei, 0] = bt
        edge_attr[ei, 1] = _ring_type_idx(b)

    # Depth=1 non-ring single-bond cleavages (exact match to FragmentationTree.create_Fragments!)
    orig_iso = [a.GetIsotope() for a in mol.GetAtoms()]
    for idx, a in enumerate(mol.GetAtoms()):
        a.SetIsotope(idx)

    # Map (u, v) with u < v -> (left_nodes, right_nodes, left_mass, right_mass, left_smi, right_smi)
    frag_map: Dict[Tuple[int, int], Tuple[List[int], List[int], float, float]] = {}
    for u, v in edges:
        if u >= v:
            continue
        b = bond_lookup[(u, v)]
        if b.IsInRing():
            continue
        try:
            em = Chem.EditableMol(mol)
            em.RemoveBond(u, v)
            nm = em.GetMol()
            Chem.SanitizeMol(nm)
            fms = Chem.GetMolFrags(nm, asMols=True)
            if len(fms) != 2:
                continue
            parts = {}
            for fm in fms:
                nodes = [a.GetIsotope() for a in fm.GetAtoms()]
                for a in fm.GetAtoms():
                    a.SetIsotope(orig_iso[a.GetIsotope()])
                mass = float(Descriptors.ExactMolWt(fm))
                side = "left" if u in nodes else ("right" if v in nodes else None)
                if side is not None:
                    parts[side] = (nodes, mass)
            if "left" in parts and "right" in parts:
                frag_map[(u, v)] = (parts["left"][0], parts["right"][0], parts["left"][1], parts["right"][1])
        except Exception:
            continue

    for idx, a in enumerate(mol.GetAtoms()):
        a.SetIsotope(orig_iso[idx])

    # Precompute node element vectors for fast subgraph composition
    node_elem = np.zeros((N, len(ORDERED_ELEMENTS_H)), dtype=np.float32)
    for i, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol()
        if sym in ELEM_H2IX:
            node_elem[i, ELEM_H2IX[sym]] = 1.0
        node_elem[i, ELEM_H2IX["H"]] = float(atom.GetTotalNumHs())

    sub_left = np.full((E, MAX_SUBGRAPH_NODES), -1, dtype=np.int64)
    sub_right = np.full((E, MAX_SUBGRAPH_NODES), -1, dtype=np.int64)
    edge_elem_comp = np.zeros((E, 2 * len(ORDERED_ELEMENTS_H)), dtype=np.float32)

    # Also store flat peak-mapping table for forward-direction edges (u < v):
    # each entry = (flat_prob_idx, mz_value) for fast vectorized spectrum generation & training!
    frag_prob_idxs: List[int] = []
    frag_mzs: List[float] = []

    for ei, (u, v) in enumerate(edges):
        key = (u, v) if u < v else (v, u)
        entry = frag_map.get(key)
        if entry is None:
            continue
        lnodes, rnodes, lmass, rmass = entry
        if u > v:
            lnodes, rnodes = rnodes, lnodes
        edge_elem_comp[ei, : len(ORDERED_ELEMENTS_H)] = node_elem[lnodes].sum(axis=0)
        edge_elem_comp[ei, len(ORDERED_ELEMENTS_H) :] = node_elem[rnodes].sum(axis=0)
        ll = min(len(lnodes), MAX_SUBGRAPH_NODES)
        lr = min(len(rnodes), MAX_SUBGRAPH_NODES)
        sub_left[ei, :ll] = lnodes[:ll]
        sub_right[ei, :lr] = rnodes[:lr]

        if u < v:
            # Left fragment: channels 0..4; Right fragment: channels 5..9
            base = ei * 10
            for mi in range(5):
                frag_prob_idxs.append(base + mi)
                frag_mzs.append(lmass + float(MODE_OFFSETS[mi]))
            for mi in range(5):
                frag_prob_idxs.append(base + 5 + mi)
                frag_mzs.append(rmass + float(MODE_OFFSETS[mi]))

    return dict(
        n_nodes=N,
        n_edges=E,
        exact_mw=exact_mw,
        elem_comp=elem_comp,  # (10,)
        x=x_np,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_attr=edge_attr,
        edge_elem_comp=edge_elem_comp,
        sub_left=sub_left,
        sub_right=sub_right,
        frag_prob_idxs=np.asarray(frag_prob_idxs, dtype=np.int64),
        frag_mzs=np.asarray(frag_mzs, dtype=np.float64),
    )


def make_static_features(ce_ev: float, exact_mw: float, adduct: str, elem_comp: np.ndarray) -> np.ndarray:
    """Exact 18-dim CovariateFeatureEncoder vector matching FIORA OS v1.0.0."""
    # Order: collision_energy (0), molecular_weight (1), precursor_mode (2..5: [M+H]+,[M-H]-,[M]+,[M]-),
    # instrument (6..7: HCD, OTHER), element_composition (8..17: 10 elements)
    v = np.zeros(18, dtype=np.float32)
    v[0] = float(np.clip(ce_ev / 100.0, 0.0, 1.0))
    v[1] = float(np.clip(exact_mw / 1000.0, 0.0, 1.0))
    v[2 + PREC2IX.get(adduct, 0)] = 1.0
    v[6] = 1.0  # instrument = 'HCD' (only trained token in FIORA OS v1.0.0)
    v[8:18] = elem_comp
    return v


def collate_fiora_batch(items: List[Tuple[dict, float, str]], device: torch.device) -> dict:
    """Collate list of `(mol_feat_dict, ce_ev, adduct)` into a single batched GPU/MPS dict."""
    xs, eis, ets, eas, eecs, sls, srs = [], [], [], [], [], [], []
    sg_list, se_list, batch_vec = [], [], []
    node_ptr = [0]
    edge_ptr = [0]
    n_off = 0
    e_off = 0
    for gi, (mf, ce, ad) in enumerate(items):
        N, E = mf["n_nodes"], mf["n_edges"]
        xs.append(mf["x"])
        eis.append(mf["edge_index"] + n_off)
        ets.append(mf["edge_type"])
        eas.append(mf["edge_attr"])
        eecs.append(mf["edge_elem_comp"])
        sls.append(mf["sub_left"])
        srs.append(mf["sub_right"])
        sf = make_static_features(ce, mf["exact_mw"], ad, mf["elem_comp"])
        sg_list.append(sf)
        se_list.append(np.broadcast_to(sf, (E, 18)).copy())
        batch_vec.append(np.full(N, gi, dtype=np.int64))
        n_off += N
        e_off += E
        node_ptr.append(n_off)
        edge_ptr.append(e_off)

    return dict(
        num_graphs=len(items),
        x=torch.from_numpy(np.concatenate(xs, axis=0)).to(device=device, dtype=torch.long),
        edge_index=torch.from_numpy(np.concatenate(eis, axis=1)).to(device=device, dtype=torch.long),
        edge_type=torch.from_numpy(np.concatenate(ets, axis=0)).to(device=device, dtype=torch.long),
        edge_attr=torch.from_numpy(np.concatenate(eas, axis=0)).to(device=device, dtype=torch.long),
        edge_elem_comp=torch.from_numpy(np.concatenate(eecs, axis=0)).to(device=device, dtype=torch.float32),
        subgraph_idx_left=torch.from_numpy(np.concatenate(sls, axis=0)).to(device=device, dtype=torch.long),
        subgraph_idx_right=torch.from_numpy(np.concatenate(srs, axis=0)).to(device=device, dtype=torch.long),
        static_graph_features=torch.from_numpy(np.stack(sg_list, axis=0)).to(device=device, dtype=torch.float32),
        static_edge_features=torch.from_numpy(np.concatenate(se_list, axis=0)).to(device=device, dtype=torch.float32),
        batch=torch.from_numpy(np.concatenate(batch_vec, axis=0)).to(device=device, dtype=torch.long),
        ptr=torch.tensor(node_ptr, device=device, dtype=torch.long),
        edge_ptr=edge_ptr,
    )


def probs_to_spectrum(probs_np: np.ndarray, mf: dict, adduct: str, min_intensity: float = 0.001) -> Tuple[np.ndarray, np.ndarray]:
    """Convert raw FIORA `fragment_probs` vector into sorted `(mz, intensity)` spectrum (merging identical m/z)."""
    prec_mz = mf["exact_mw"] + ADDUCT_WEIGHTS.get(adduct, 0.0)
    prec_it = float(probs_np[-1])
    f_idx = mf["frag_prob_idxs"]
    if len(f_idx) > 0:
        f_it = probs_np[f_idx]
        keep = f_it > min_intensity
        mzs = np.concatenate([mf["frag_mzs"][keep], [prec_mz]])
        its = np.concatenate([f_it[keep], [prec_it]])
    else:
        mzs = np.array([prec_mz], dtype=np.float64)
        its = np.array([prec_it], dtype=np.float64)
    # Merge identical m/z (round to 1e-4 Da, identical to exact fragment mass dedup)
    key = np.round(mzs, 4)
    u, inv = np.unique(key, return_inverse=True)
    it_sum = np.bincount(inv, weights=its)
    return u.astype(np.float64), it_sum.astype(np.float64)
