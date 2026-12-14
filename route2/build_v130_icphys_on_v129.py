#!/usr/bin/env python3
"""Builder for `v130_icphys_v2_on_v129` (100% Option-A Spotless, 1-Var over `v129`).

Keeps `ds=22` unchanged and mounts brand-new private MIT Kaggle Model
`johnnyhyland/casmi-2026-icphys-v2-assets/PyTorch/v1/1` (`~24 MB`, ZERO conflict with `day2-sub5-assets`)!
Layers our 5th orthogonal MS/MS paradigm **`IsomerCrossPhys-OptA-v2`** (Discriminative Molecular-Graph x
Observed-Peak Cross-Attention + Listwise Same-Formula Isomer SetTransformer, 100% `train.parquet`-ONLY)
directly into Cell 47 `raw_mono` for BOTH POS/DUAL and NEG-ONLY molecules:
  - POS / POS+NEG (`ICE/GL` covered):
      `[0.50 ICE, 0.50 GL, 0.35 C2MS-POS, (0.25 C2MS-NEG), 0.25 DreamsFP-D2-OptA, w_icp_pos ICPhys-v2]`
  - NEG-ONLY (`ICE=0, GL=0`):
      `[1.00 C2MS-NEG, 0.80 DreamsFP-D2-OptA, w_icp_neg ICPhys-v2]`

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations
import os

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))

from route2.build_day2_sub5_super import audit_notebook

ANCHOR_BEFORE_RERANK = "            # 3) 5-Channel Unified Dual-Polarity + Inverse-Transformer `raw_mono` Fusion!"
ANCHOR_POS_DREAMS = """                    if _ndr >= 2:
                        _maps.append(_drm)
                        _ws.append(0.25)
                        _st47['pos_dreams_5ch'] += 1"""
ANCHOR_NEG_DREAMS = """                    if _ndr >= 2:
                        _nmaps.append(_drm); _nws.append(0.80)"""
ANCHOR_ST47_INIT = """                pos_dreams_5ch=0, neg_reranked=0, neg_dreams_2ch=0,"""
ANCHOR_MF_DICTS = """                _drm = _dr_all_out.get(_mf, {}) if isinstance(_dr_all_out.get(_mf, {}), dict) else {}"""
ANCHOR_NDR = """                _ndr = _v129_valid_cnt(_drm, _t25)"""
ANCHOR_SMOKE_ASSERT = "and _FW.get('fusion_4ch', {}).get('pos_dreams_5ch', 0) >= 1"


def make_icphys_call_block(ckpt_glob: str, max_views: int = 4) -> str:
    return f"""            # 2b) 5th-Paradigm `IsomerCrossPhys-OptA-v2` (100% `train.parquet`-ONLY GNN x Peak Cross-Attn + Listwise Isomer Transformer!)
            _icp_out = {{}}
            _FW['icphys'] = dict(status='not_run')
            try:
                _icp_h_hits = sorted([p for p in Path('/kaggle/input').rglob('icphys_cell47_helper.py')], key=lambda p: len(str(p)))
                _icp_m_hits = sorted([p for p in Path('/kaggle/input').rglob('isomer_crossphys.py')], key=lambda p: len(str(p)))
                _icp_ckpts = sorted([p for p in Path('/kaggle/input').rglob('{ckpt_glob}')], key=lambda p: p.name)
                assert _icp_h_hits and _icp_m_hits and _icp_ckpts, f'Missing ICPhys-v2 assets: h={{len(_icp_h_hits)}} m={{len(_icp_m_hits)}} ck={{len(_icp_ckpts)}}'
                for _sp_ic in (str(_icp_h_hits[0].parent), str(_icp_m_hits[0].parent), str(_icp_m_hits[0].parent.parent if _icp_m_hits[0].parent.name == 'lm' else _icp_m_hits[0].parent)):
                    if _sp_ic not in _sys.path:
                        _sys.path.insert(0, _sp_ic)
                if 'lm' in _sys.modules and hasattr(_sys.modules['lm'], '__path__') and str(_icp_m_hits[0].parent) not in _sys.modules['lm'].__path__:
                    _sys.modules['lm'].__path__.append(str(_icp_m_hits[0].parent))
                import icphys_cell47_helper as _icph47
                _icp_dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
                _icp_out, _icp_aud = _icph47.score_top25_with_icphys(
                    test_parquet=Path(_test_hits[0]),
                    all_cands_by_mid=_all_cands_by_mid,
                    formulas_by_mid=_formulas_by_mid,
                    ckpt_paths=_icp_ckpts,
                    device=_icp_dev,
                    batch_groups=20 if _icp_dev.type == 'cuda' else 8,
                    max_views={int(max_views)},
                    is_rerun=bool(globals().get('IS_RERUN', False)),
                )
                _FW['icphys'] = _icp_aud
                print(f"[icegl2-icphys-v2] {{json.dumps(_icp_aud)}}", flush=True)
            except Exception as _eic:
                _FW['icphys'] = dict(status=f'err: {{type(_eic).__name__}}: {{str(_eic)[:180]}}')
                if not globals().get('IS_RERUN'):
                    raise
                print(f"[icegl2-icphys-v2] fallback in rerun: {{_eic}}", flush=True)

"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=str(SCR / "jh_push_v129_dreams4ch_rrf_on_v127"))
    ap.add_argument("--out-dir", default=str(SCR / "jh_push_v130_icphys_v2_on_v129"))
    ap.add_argument("--model-source", default="johnnyhyland/casmi-2026-icphys-v2-assets/PyTorch/v1/1")
    ap.add_argument("--ckpt-glob", default="isomer_crossphys_optA_v2*.pt")
    ap.add_argument("--w-icp-pos", type=float, default=0.65)
    ap.add_argument("--w-icp-neg", type=float, default=0.40)
    ap.add_argument("--max-views", type=int, default=6)
    ap.add_argument("--slug", default="casmi-2026-route-2-v124-100-option-a")
    ap.add_argument("--title", default="CASMI 2026 Route-2 v124 (100% Option-A)")
    ap.add_argument("--audit-tag", default="FINAL-AUDIT-V130-ICPHYS-V2")
    args = ap.parse_args()

    base_dir = Path(args.base_dir)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(base_dir, out_dir)

    nb_path = next(out_dir.glob("*.ipynb"))
    meta_path = out_dir / "kernel-metadata.json"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    owner = meta["id"].split("/")[0]
    meta["id"] = f"{owner}/{args.slug}"
    new_nb_path = out_dir / f"{args.slug}.ipynb"
    if new_nb_path != nb_path:
        nb_path.rename(new_nb_path)
        nb_path = new_nb_path
    meta["code_file"] = nb_path.name
    meta["title"] = args.title
    meta["is_private"] = True
    meta["keywords"] = ["gpu"]

    ms = list(meta.get("model_sources", []))
    if args.model_source not in ms:
        ms.append(args.model_source)
    meta["model_sources"] = ms

    c47 = "".join(nb["cells"][47]["source"])
    for anc in (ANCHOR_BEFORE_RERANK, ANCHOR_POS_DREAMS, ANCHOR_NEG_DREAMS, ANCHOR_ST47_INIT, ANCHOR_MF_DICTS, ANCHOR_NDR, ANCHOR_SMOKE_ASSERT):
        assert anc in c47, f"Missing anchor in Cell 47: {anc[:80]}"

    c47 = c47.replace(ANCHOR_BEFORE_RERANK, make_icphys_call_block(args.ckpt_glob, args.max_views) + ANCHOR_BEFORE_RERANK, 1)
    c47 = c47.replace(ANCHOR_ST47_INIT, ANCHOR_ST47_INIT + " pos_icphys_6ch=0, neg_icphys_3ch=0,", 1)
    c47 = c47.replace(
        ANCHOR_MF_DICTS,
        ANCHOR_MF_DICTS + "\n                _icm = _icp_out.get(_mf, {}) if isinstance(_icp_out.get(_mf, {}), dict) else {}",
        1,
    )
    c47 = c47.replace(ANCHOR_NDR, ANCHOR_NDR + "\n                _nic = _v129_valid_cnt(_icm, _t25)", 1)
    c47 = c47.replace(
        ANCHOR_POS_DREAMS,
        ANCHOR_POS_DREAMS
        + f"\n                    if _nic >= 2:\n                        _maps.append(_icm)\n                        _ws.append({args.w_icp_pos:.2f})\n                        _st47['pos_icphys_6ch'] += 1",
        1,
    )
    c47 = c47.replace(
        ANCHOR_NEG_DREAMS,
        ANCHOR_NEG_DREAMS
        + f"\n                    if _nic >= 2:\n                        _nmaps.append(_icm); _nws.append({args.w_icp_neg:.2f})\n                        _st47['neg_icphys_3ch'] += 1",
        1,
    )
    c47 = c47.replace(
        ANCHOR_SMOKE_ASSERT,
        ANCHOR_SMOKE_ASSERT + " and _FW.get('icphys', {}).get('status') == 'ok' and _FW.get('icphys', {}).get('scored_mols', 0) >= 1 and _FW.get('fusion_4ch', {}).get('pos_icphys_6ch', 0) >= 1",
        1,
    )
    nb["cells"][47]["source"] = [c47]

    c49 = "".join(nb["cells"][49]["source"])
    c49 = re.sub(r"FINAL-AUDIT-V[A-Z0-9_-]+", args.audit_tag, c49)
    nb["cells"][49]["source"] = [c49]

    nb_path.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    audit_notebook(nb_path, meta_path)
    print(f"[DONE] Built {out_dir} -> {nb_path.name} ({nb_path.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
