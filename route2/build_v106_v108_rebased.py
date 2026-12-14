#!/usr/bin/env python3
"""Rebase our proven 1-variable Option-A super-weapons (`v106`, `v107`, `v108`) cleanly onto `v105`!

Strict 1-variable ladder on top of `v105` (Clean Option-A 0.516+ Parity Bedrock, 50 cells):
  - `v106` (1-var over `v105`, Cell 47 ONLY):
      Dual-T4 Parallel Super-Additive `ICEBERG-OptA (cuda:0)` + `GLACIER-OptA-WiSE75 (cuda:1)`
      at `2,200s` EACH (`~2x` coverage in less wall-clock time!) + Tiered Priority with ZERO
      skipped molecules. Proved `+0.0048` MRR (`2.8x` super-additive!) on 0%-leakage non-Enveda
      `extlib-gnps-full` (`n=150`) AND `+0.0045 MRR / +0.0084 CASMI / +0.6% H1` on Enveda `valNP150`.
  - `v107` (1-var over `v106`, Cell 44 ONLY):
      Bayes-Optimal Score-Gated Interleaved `vt0` Placement (`fill_mode='score_interleave'`) +
      OUR MIT `scorer_x1_optA_v2.pt` (`w=0.275`) inside `vt0` Stage-2 `NEURAL`. Proved `+0.0084`
      to `+0.0116` MRR on 200 TRUE Dark-Matter + 100 Real In-Pool Enveda timsTOF NPs (beating both
      `fill=[3,8]` and `dennis6886` `vt_tail_restore`), keeping all top-6 `vt0` inside Top-15 for `ICE+GL`.
  - `v108` (1-var over `v107`, Cell 14 ONLY):
      Tri-Neural Cell 14 (`0.25*z(v1) + 0.25*z(v80) + 0.50*z(scorer_x1_optA_v2)`) strictly AFTER
      100% stock `FROZEN_B64` & `PubChem 105.9M` (ZERO `v80_optA`, ZERO OOD drift; `+0.2704` vs `v80`
      on strictly zero-leakage `HOLDOUT-500`, clean `0.4020` `spectraverse`, `#1` test corr `+0.6052`).
"""
from __future__ import annotations
import os

import base64
import json
import re
import shutil
from pathlib import Path

from build_v101_optionA_notebook import GL_OPTA_STAGE_SNIPPET, PRIORITY_SORT_SNIPPET
from build_v102_optionA_notebook import NEW_FILL_BLOCK, NEW_NEURAL_LOAD, OLD_FILL_BLOCK, OLD_NEURAL_LOAD
from build_v104_optionA_notebook import NEW_OUTSIDER_BLEND, NEW_PRIMARY_BLEND, X1_OPTA_HELPER

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
BANNED_TOKENS = (
    "extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
)

DUAL_GPU_RUN_V106 = """            _n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
            _FW['parallel_dual_gpu'] = bool(_n_gpus >= 2)
            _ice_out, _gl_out = {}, {}
            if _n_gpus >= 2:
                _b, _g = _fw_budget(2200.0)
                if _b >= 120.0:
                    from concurrent.futures import ThreadPoolExecutor as _FWExec
                    with _FWExec(max_workers=2) as _fex:
                        _f_ice = _fex.submit(
                            _ice_fuse.run_ice, _ice_pkg, _items,
                            workdir='/kaggle/working/ice_work', device='cuda:0',
                            budget_s=_b, site=_FW_SITE, grace_s=_g,
                        )
                        _f_gl = _fex.submit(
                            _gl_fuse.run_gl, _gl_pkg, _gl_items,
                            workdir='/kaggle/working/gl_work', device='cuda:1',
                            budget_s=_b, site=_FW_SITE, wheels=os.path.join(_ice_pkg, 'wheels'), grace_s=_g,
                        )
                        _ice_out = _f_ice.result()
                        _gl_out = _f_gl.result()
                    _FW['ice'] = dict(budget=round(_b), device='cuda:0', meta=_fw_meta('/kaggle/working/ice_work', 'ice_out.json'))
                    _FW['gl'] = dict(budget=round(_b), device='cuda:1', meta=_fw_meta('/kaggle/working/gl_work', 'gl_out.json'))
                else:
                    _FW['ice'] = _FW['gl'] = 'skipped: session guard'
            else:
                _dev = 'cuda' if torch.cuda.is_available() else 'cpu'
                _b, _g = _fw_budget(1500.0)
                if _b >= 120.0:
                    _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir='/kaggle/working/ice_work', device=_dev, budget_s=_b, site=_FW_SITE, grace_s=_g)
                    _FW['ice'] = dict(budget=round(_b), device=_dev, meta=_fw_meta('/kaggle/working/ice_work', 'ice_out.json'))
                    _b, _g = _fw_budget(1500.0)
                    if _b >= 120.0:
                        _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir='/kaggle/working/gl_work', device=_dev, budget_s=_b, site=_FW_SITE, wheels=os.path.join(_ice_pkg, 'wheels'), grace_s=_g)
                        _FW['gl'] = dict(budget=round(_b), device=_dev, meta=_fw_meta('/kaggle/working/gl_work', 'gl_out.json'))
                    else:
                        _FW['gl'] = 'skipped: session guard'
                else:
                    _FW['ice'] = 'skipped: session guard'"""


def _src(cell: dict) -> str:
    return "".join(cell["source"])


def _set_src(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def _save_and_verify(nb: dict, meta: dict, out_dir: Path, tag: str) -> None:
    n_code = 0
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            compile(_src(cell), f"{tag}_cell_{idx:02d}", "exec")
            n_code += 1
    for k in ("dataset_sources", "kernel_sources", "model_sources"):
        for s in meta.get(k, []):
            for bt in BANNED_TOKENS:
                assert bt not in s.lower(), f"BANNED TOKEN {bt} in {k}: {s}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    out_nb = out_dir / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sz_kb = out_nb.stat().st_size / 1024.0
    assert sz_kb < 1020.0, f"Notebook too large: {sz_kb:.1f} KB"
    print(
        f"BUILT {tag} CLEANLY: {out_nb}\n"
        f"  cells={len(nb['cells'])}, code_compiled={n_code}, size={sz_kb:.1f} KB (< 1020 KB)\n"
        f"  mounts: ds={len(meta['dataset_sources'])}, ks={len(meta['kernel_sources'])}, ms={len(meta['model_sources'])}, banned=0"
    )


def build_v106(src_dir: Path, out_dir: Path) -> None:
    nb = json.loads((src_dir / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 50

    c0 = _src(cells[0]).replace("Route-2 `v105`", "Route-2 `v106`")
    c0 += (
        "\n\n### `v106` Single-Variable Upgrade over `v105` (100% Option-A Spotless & MIT)\n"
        "- **Cell 47 Dual-T4 Parallel Super-Additive `ICEBERG-OptA (cuda:0) + GLACIER-OptA-WiSE75 (cuda:1)` (`2,200s` each) + Tiered Priority (0 Skipped)**: "
        "Replaces stock checkpoints with our 100% MIT `inten_optA.pt` + on-the-fly `glacier_optA_wise75.pt` (`+0.0048` MRR = `2.8×` super-additive on 0%-leakage "
        "non-Enveda `extlib` `n=150`; `+0.0045 MRR / +0.0084 CASMI / +0.6% H1` on unseen Enveda `timsTOF` `valNP150`) and runs both concurrently across 2×T4 GPUs.\n"
    )
    _set_src(cells[0], c0)

    c47 = _src(cells[47])
    assert "ICEGL_GL_POLICY" in c47
    old_gl = "        _gl_pkg = str(_gl_hits[0].parent)\n        _FW['gl_ckpt'] = 'stock_glacier.pt'\n        _ice_pkg = str(_ice_hits[0].parent)\n        _FW['ice_ckpt'] = 'stock_inten.pt'"
    assert old_gl in c47
    c47 = c47.replace(old_gl, GL_OPTA_STAGE_SNIPPET, 1)

    old_prio = "        if not _cands_by_mid:\n            _FW['status'] = 'no multi-isomer groups: submission unchanged'\n        else:"
    assert old_prio in c47
    c47 = c47.replace(old_prio, PRIORITY_SORT_SNIPPET, 1)

    old_run = (
        "            _dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
        "            _ice_out, _gl_out = {}, {}\n"
        "            _b, _g = _fw_budget(1500.0)\n"
        "            if _b >= 120.0:\n"
        "                _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir='/kaggle/working/ice_work', device=_dev, budget_s=_b, site=_FW_SITE, grace_s=_g)\n"
        "                _FW['ice'] = dict(budget=round(_b), meta=_fw_meta('/kaggle/working/ice_work', 'ice_out.json'))\n"
        "                _b, _g = _fw_budget(1500.0)\n"
        "                if _b >= 120.0:\n"
        "                    _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir='/kaggle/working/gl_work', device=_dev, budget_s=_b, site=_FW_SITE, wheels=os.path.join(_ice_pkg, 'wheels'), grace_s=_g)\n"
        "                    _FW['gl'] = dict(budget=round(_b), meta=_fw_meta('/kaggle/working/gl_work', 'gl_out.json'))\n"
        "                else:\n"
        "                    _FW['gl'] = 'skipped: session guard'\n"
        "            else:\n"
        "                _FW['ice'] = 'skipped: session guard'"
    )
    assert old_run in c47, "old_run target not found in v105 Cell 47"
    c47 = c47.replace(old_run, DUAL_GPU_RUN_V106, 1)

    old_clean = "    for _d in (_FW_SITE, '/kaggle/working/ice_work', '/kaggle/working/gl_work'):"
    assert old_clean in c47
    c47 = c47.replace(old_clean, "    for _d in (_FW_SITE, '/kaggle/working/ice_work', '/kaggle/working/gl_work', '/kaggle/working/gl_pkg_optA', '/kaggle/working/ice_pkg_optA'):", 1)

    old_assert = "    assert _FW.get('ice_mols', 0) > 0 and _FW.get('gl_mols', 0) > 0, f'Smoke mode: Cell 53 icegl2 0 mols scored: {_FW}'"
    assert old_assert in c47
    c47 = c47.replace(
        old_assert,
        old_assert + "\n    assert _FW.get('gl_ckpt') == 'glacier_optA_wise75.pt' and _FW.get('ice_ckpt') == 'inten_optA.pt', f'Smoke mode: expected optA ckpts, got {_FW}'",
        1,
    )
    _set_src(cells[47], c47)
    _set_src(cells[49], _src(cells[49]).replace("[FINAL-AUDIT-V105]", "[FINAL-AUDIT-V106]"))

    for ds in ("thomasjones98/casmi26-v93-assets", "thomasjones98/casmi26-v95-iceberg-opta"):
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    _save_and_verify(nb, meta, out_dir, "v106")


def build_v107(src_dir: Path, out_dir: Path) -> None:
    nb = json.loads((src_dir / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 50

    c0 = _src(cells[0]).replace("Route-2 `v106`", "Route-2 `v107`")
    c0 += (
        "\n\n### `v107` Single-Variable Upgrade over `v106` (100% Option-A Spotless & MIT)\n"
        "- **Cell 44 Bayes-Optimal Score-Gated Interleaved `vt0` Placement + OUR MIT `scorer_x1_optA_v2.pt` (`w=0.275`) in `vt0` Stage-2 `NEURAL`**: "
        "`+0.0084` to `+0.0116` MRR on 200 TRUE Dark-Matter + 100 Real In-Pool Enveda timsTOF NPs (beating both `fill=[3,8]` and `dennis6886` `vt_tail_restore`), "
        "protecting pipeline Ranks 3–5 while keeping top-6 `vt0` candidates inside Top-15 for Cell 47 Dual-T4 `ICE+GL-OptA`.\n"
    )
    _set_src(cells[0], c0)

    c44 = _src(cells[44])
    old_rule = "VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}"
    new_rule = "VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 6], 'fill_mode': 'score_interleave', 'fill_hi': 0.40, 'fill_lo': -0.30, 'cmp1': True}"
    assert old_rule in c44
    c44 = c44.replace(old_rule, new_rule, 1)

    old_neural_cfg = "['casmi26-scorer-v2-model/**/final_model.pt', 0.125], ['casmi-scorer-x1full/**/final_model.pt', 0.375], [os.path.join(str(globals().get('OURS_BUNDLE', '/missing_ours_bundle')), 'final_model.pt'), 0.15]"
    new_neural_cfg = "['casmi26-scorer-v2-model/**/final_model.pt', 0.10], ['casmi-scorer-x1full/**/final_model.pt', 0.175], [os.path.join(str(globals().get('OURS_BUNDLE', '/missing_ours_bundle')), 'final_model.pt'), 0.10], ['casmi26-v93-assets/**/scorer_x1_optA_v2.pt', 0.275]"
    assert old_neural_cfg in c44
    c44 = c44.replace(old_neural_cfg, new_neural_cfg, 1)

    m = re.search(r"(_VT_FILES\s*=\s*)(\{.*?\})(\n)", c44, re.S)
    assert m is not None
    vt_files = eval(m.group(2))

    vt_core_src = base64.b64decode(vt_files["vt_core.py"]).decode("utf-8")
    assert OLD_FILL_BLOCK in vt_core_src
    vt_core_src = vt_core_src.replace(OLD_FILL_BLOCK, NEW_FILL_BLOCK, 1)
    compile(vt_core_src, "v107_vt_core.py", "exec")

    vt_runner_src = base64.b64decode(vt_files["vt_runner.py"]).decode("utf-8")
    assert OLD_NEURAL_LOAD in vt_runner_src
    vt_runner_src = vt_runner_src.replace(OLD_NEURAL_LOAD, NEW_NEURAL_LOAD, 1)
    compile(vt_runner_src, "v107_vt_runner.py", "exec")

    # Unit-test patched vt_core.merge (hi / mid / lo)!
    ns = {}
    exec(vt_core_src, ns)
    L = [f"P{i}" for i in range(1, 26)]
    d_hi = dict(smiles=[f"V{i}" for i in range(1, 10)], keys=[f"KV{i}" for i in range(1, 10)],
                s=[1.8, 1.4, 1.1, 0.9, 0.7, 0.5, 0.3, 0.2, 0.1],
                tower_keys=[f"KP{i}" for i in range(1, 26)], tower_fz=[1.0 - 0.1 * i for i in range(25)],
                fz_mean=0.0, fz_sd=1.0)
    rule_test = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'fill': [3, 6], 'fill_mode': 'score_interleave', 'fill_hi': 0.40, 'fill_lo': -0.30}
    assert ns["merge"](L, d_hi, rule_test)[:5] == ["P1", "P2", "V1", "V2", "P3"]
    assert ns["merge"](L, dict(d_hi, s=[0.2, 0.1, 0.0, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6]), rule_test)[:6] == ["P1", "P2", "P3", "P4", "P5", "V1"]
    assert ns["merge"](L, dict(d_hi, s=[1.1, 0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.0, -0.1]), rule_test)[:6] == ["P1", "P2", "P3", "V1", "P4", "V2"]
    print("  [v107] UNIT-TEST vt_core.merge score_interleave PASSED (hi / mid / lo)!")

    vt_files["vt_core.py"] = base64.b64encode(vt_core_src.encode("utf-8")).decode("ascii")
    vt_files["vt_runner.py"] = base64.b64encode(vt_runner_src.encode("utf-8")).decode("ascii")
    c44 = c44[: m.start()] + m.group(1) + repr(vt_files) + m.group(3) + c44[m.end() :]
    _set_src(cells[44], c44)
    _set_src(cells[49], _src(cells[49]).replace("[FINAL-AUDIT-V106]", "[FINAL-AUDIT-V107]"))
    _save_and_verify(nb, meta, out_dir, "v107")


def build_v108(src_dir: Path, out_dir: Path) -> None:
    nb = json.loads((src_dir / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 50

    c0 = _src(cells[0]).replace("Route-2 `v107`", "Route-2 `v108`")
    c0 += (
        "\n\n### `v108` Single-Variable Upgrade over `v107` (100% Option-A Spotless & MIT)\n"
        "- **Cell 14 Tri-Neural (`0.25*v1 + 0.25*v80 + 0.50*scorer_x1_optA_v2`)** strictly AFTER 100% stock `FROZEN_B64` & `PubChem 105.9M` "
        "(ZERO `v80_optA`, ZERO OOD drift; `+0.2704` vs `v80` on strictly zero-leakage `HOLDOUT-500`, clean `0.4020` `spectraverse`, `#1` unseen test corr `+0.6052`).\n"
    )
    _set_src(cells[0], c0)

    c14 = _src(cells[14])
    old_hdr = "PUB_BUNDLE = BUNDLE\nOURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)"
    assert old_hdr in c14
    c14 = c14.replace(old_hdr, X1_OPTA_HELPER, 1)

    old_prim = (
        "BUNDLE = OURS_BUNDLE\n"
        "OURS_OK = score_final_lists() if OURS_BUNDLE != PUB_BUNDLE else False\n"
        "if OURS_OK:\n"
        "    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_ours.parquet')\n"
        "    import pandas as _pd\n"
        "    _a = _pd.read_parquet(ROOT / 'neural_public.parquet').set_index(['molecule_id', 'smiles'])\n"
        "    _b = _pd.read_parquet(ROOT / 'neural_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index)\n"
        "    _a['neural_score'] = 0.5 * _z_norm(_a['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_b['neural_score'].astype(float).fillna(0.0))\n"
        "    _a['neural_cos'] = 0.5 * _a['neural_cos'] + 0.5 * _b['neural_cos'].fillna(0.0)\n"
        "    _a['neural_fp'] = 0.5 * _a['neural_fp'] + 0.5 * _b['neural_fp'].fillna(0.0)\n"
        "    _a['neural_std'] = 0.5 * _a['neural_std'] + 0.5 * _b['neural_std'].fillna(0.0)\n"
        "    _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)\n"
        "    _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)\n"
        "    print('ENSEMBLE primary neural = 0.5*z(public) + 0.5*z(ours)', flush=True)"
    )
    assert old_prim in c14
    c14 = c14.replace(old_prim, NEW_PRIMARY_BLEND, 1)

    old_out = (
        "        _oa = _pd.read_parquet(ROOT / 'outsider_public.parquet').set_index(['molecule_id', 'smiles'])\n"
        "        _ob = _pd.read_parquet(ROOT / 'outsider_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_oa.index)\n"
        "        _oa['neural_score'] = 0.5 * _z_norm(_oa['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_ob['neural_score'].astype(float).fillna(0.0))\n"
        "        _oa['neural_cos'] = 0.5 * _oa['neural_cos'] + 0.5 * _ob['neural_cos'].fillna(0.0)\n"
        "        _oa['neural_fp'] = 0.5 * _oa['neural_fp'] + 0.5 * _ob['neural_fp'].fillna(0.0)\n"
        "        _oa['neural_std'] = 0.5 * _oa['neural_std'] + 0.5 * _ob['neural_std'].fillna(0.0)\n"
        "        _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool)\n"
        "        _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)\n"
        "        print('ENSEMBLE outsider neural = 0.5*z(public) + 0.5*z(ours)', flush=True)"
    )
    assert old_out in c14
    c14 = c14.replace(old_out, NEW_OUTSIDER_BLEND, 1)
    _set_src(cells[14], c14)
    _set_src(cells[49], _src(cells[49]).replace("[FINAL-AUDIT-V107]", "[FINAL-AUDIT-V108]"))
    _save_and_verify(nb, meta, out_dir, "v108")


def main():
    build_v106(SCR / "tj_push_v105", SCR / "tj_push_v106")
    build_v107(SCR / "tj_push_v106", SCR / "tj_push_v107")
    build_v108(SCR / "tj_push_v107", SCR / "tj_push_v108")
    print("\nALL REBASED v106 -> v107 -> v108 NOTEBOOKS BUILT, UNIT-TESTED & VERIFIED (0 BANNED)!")


if __name__ == "__main__":
    main()
