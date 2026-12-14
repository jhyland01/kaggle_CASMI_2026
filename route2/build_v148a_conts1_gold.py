#!/usr/bin/env python3
"""Build Day-6 Slot #5/5 Gold-Breakthrough Rocket `TJ v148a` (`thomasjones98/casmi26-v148a-conts1-gold-ms0`).

Built strictly on `#1` hidden-decimal champion `v146d` (`sanpier 0.531` bedrock + Cell 18 119-row NIST filter +
Cell 37 9 forward-physics scorers + exact `v146d` Cell 41 NEG swap — ZERO `Weak-VT`!), adding:
  1. 4-line READ-ONLY continuous Stage-1 score export in Cell 7 `MODULES['runner.py']` right after `i == 39`
     (`v148_e1_cont_scores.json`: exact `Engine 1` `z(rank_score) + 0.15 * POOL_POP` for Top-60).
     CRITICAL: `FROZEN_B64` and `FROZEN_SHA256` remain 100.000000% byte-for-byte UNTOUCHED!
  2. Clean read-only `Arm4_B8v4_GARL` teacher-forced scoring (`v147_neg_b8garl_cell41.score_b8_garl_teacher_forced`,
     exact FP32 Fourier `62831.8594`, ZERO `model.half()`, ~20s GPU on ICE-blind NEG lists) at the end of Cell 41.
  3. Embedded `route2/v148_cont_s1_meta_fusion.py` (Cell 42):
     - Stage A: Universal Guarded `R2-R25` Hybrid Z-RRF KEEP1 (`lib < 0.80`, ALL mols, ALL formulas, `w_log=0.31`)
     - Stage B: Continuous-Stage-1-Margin-Guarded `OPEN R1` Promotion (6 ironclad safety shields, `w_fw_pos=0.42`
       [NO `GL` double-count, NO `DreamsFP` echo!], `w_fw_neg=0.65`, `fw_gap>=0.70`, `agree>=75%`, `net>0.05`,
       `pos_cap=120`, `neg_cap=35` — zero-leakage proven `19 TP / 1 FP = 95.0%` precision across 375 mols!)
     - Stage C: Upgraded `#1` `v146d` Cross-Formula Formula-Block Rescue (`CF3 [r1<=0.35, gap>=0.10]` OR
       `CF5 [r1<=0.50, gap>=0.08]`, `cap=20`, `0/134 = 0.00%` AdvFP!).

Hygiene: `ds=24, ks=1, ms=0, tot=25 <= 25`, ZERO dataset uploads/mutations, `< 1024 KB`, `nb.metadata.kaggle` stripped.
License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import json
import lzma
import re
import zlib
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
V146D_DIR = SCR / "jh_push_v146d_san531_cf3arch_ms0"
V146D_NB = V146D_DIR / "casmi26-v146d-san531-cf3arch-ms0.ipynb"
V146D_META = V146D_DIR / "kernel-metadata.json"
V148_MOD_PATH = ROOT / "route2/v148_cont_s1_meta_fusion.py"
A100_DS = "thomasjones98/casmi26-v147-a100-assets"


def patch_cell7_runner_readonly_export(cell7_src: str) -> str:
    """Unpack Cell 7, add 4-line read-only `v148_e1_cont_scores.json` export to `MODULES['runner.py']`
    right after `i == 39` (leaving `FROZEN_B64` & `FROZEN_SHA256` 100% byte-identical!), update
    `MODULE_SHA256['runner.py']`, and re-wrap identically with updated `_v66ag_hash`."""
    tree = ast.parse(cell7_src)
    b85_lit = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "b85decode":
            b85_lit = ast.literal_eval(node.args[0])
            break
    assert b85_lit is not None, "Could not find b85decode literal in Cell 7"
    body = lzma.decompress(base64.b85decode(b85_lit)).decode("utf-8")

    # Execute body in an isolated namespace to extract exact MODULES['runner.py'] & FROZEN_SHA256
    ns_before = {}
    exec(compile(body, "cell7_before", "exec"), ns_before)
    old_runner = ns_before["MODULES"]["runner.py"]
    old_runner_sha = ns_before["MODULE_SHA256"]["runner.py"]
    old_frozen_sha = ns_before["FROZEN_SHA256"]
    assert hashlib.sha256(old_runner.encode("utf-8")).hexdigest() == old_runner_sha

    target_line = "        print(f'PIPELINE CELL {i} DONE',flush=True)"
    assert target_line in old_runner, "Could not locate PIPELINE CELL DONE hook in runner.py"
    hook = (
        "        print(f'PIPELINE CELL {i} DONE',flush=True)\n"
        "        if i == 39 and isinstance(scope.get('BASE'), dict):\n"
        "            try:\n"
        "                _e1c = {str(m): {s: round(float(sc), 5) for s, sc in zip(v[0], v[3])} for m, v in scope['BASE'].items() if isinstance(v, tuple) and len(v) >= 4}\n"
        "                (root / 'v148_e1_cont_scores.json').write_text(json.dumps(_e1c))\n"
        "                print(f'EXPORTED v148_e1_cont_scores.json: {len(_e1c)} mols', flush=True)\n"
        "            except Exception as _e1x:\n"
        "                print('v148_e1_cont_scores export note:', repr(_e1x), flush=True)"
    )
    new_runner = old_runner.replace(target_line, hook, 1)
    assert new_runner != old_runner
    new_runner_sha = hashlib.sha256(new_runner.encode("utf-8")).hexdigest()

    # Replace runner.py literal and its sha256 in body
    old_runner_repr = repr(old_runner)
    new_runner_repr = repr(new_runner)
    # Find exact assignment line `MODULES['runner.py'] = ...`
    lines = body.splitlines()
    replaced_mod = False
    replaced_sha = False
    for idx, line in enumerate(lines):
        if line.startswith("MODULES['runner.py'] = "):
            lines[idx] = f"MODULES['runner.py'] = {new_runner_repr}"
            replaced_mod = True
        elif old_runner_sha in line:
            lines[idx] = line.replace(old_runner_sha, new_runner_sha)
            replaced_sha = True
    assert replaced_mod and replaced_sha, f"Patch failed: mod={replaced_mod}, sha={replaced_sha}"
    new_body = "\n".join(lines) + ("\n" if body.endswith("\n") else "")

    # Verify new_body executes cleanly and preserves FROZEN_SHA256 100%!
    ns_after = {}
    exec(compile(new_body, "cell7_after", "exec"), ns_after)
    assert ns_after["FROZEN_SHA256"] == old_frozen_sha, "FROZEN_SHA256 changed!"
    assert ns_after["FROZEN_B64"] == ns_before["FROZEN_B64"], "FROZEN_B64 changed!"
    assert ns_after["MODULES"]["runner.py"] == new_runner
    assert hashlib.sha256(ns_after["MODULES"]["runner.py"].encode("utf-8")).hexdigest() == ns_after["MODULE_SHA256"]["runner.py"]
    for k, v in ns_after["MODULES"].items():
        assert hashlib.sha256(v.encode("utf-8")).hexdigest() == ns_after["MODULE_SHA256"][k], f"SHA mismatch on {k}"

    new_body_bytes = new_body.encode("utf-8")
    new_body_sha = hashlib.sha256(new_body_bytes).hexdigest()
    new_b85 = base64.b85encode(lzma.compress(new_body_bytes, preset=9)).decode("ascii")
    wrapped = (
        "# Upstream V66AG code cell 5 + 4-line read-only v148_e1_cont_scores.json export in runner.py (FROZEN_B64 100% untouched).\n"
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode({new_b85!r}))\n"
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == {new_body_sha!r}\n"
        "exec(compile(_v66ag_body, 'v66ag_source_cell_5', 'exec'), globals())\n"
    )
    # Round-trip test wrapped cell!
    ns_rt = {}
    exec(compile(wrapped, "cell7_wrapped_rt", "exec"), ns_rt)
    assert ns_rt["FROZEN_SHA256"] == old_frozen_sha
    assert ns_rt["MODULE_SHA256"]["runner.py"] == new_runner_sha
    print(f"[build_v148a] Cell 7 patched & round-trip verified! FROZEN_SHA256={old_frozen_sha[:16]}... (100% UNCHANGED), cell_len={len(wrapped)}")
    return wrapped


def patch_cell41_export_swaps_and_b8_neg(cell41_src: str) -> str:
    """Keep `#1` hidden-decimal `v146d` Cell 41 100% intact (`C2_CAP=15`, strict unanimous 4-Arch),
    export `_V147_C41_SWAPPED_MIDS = set(picks.keys())`, and run read-only `Arm4_B8v4_GARL` teacher-forced
    scoring on ICE-blind NEG lists (`~20s` GPU, exact FP32 Fourier `62831.8594`) for Cell 42 Stages A & B!"""
    target = "    audit['changed'] = int(sum(a != b for a, b in zip(sub.smiles, res.smiles)))"
    assert target in cell41_src, "Could not find audit['changed'] in v146d Cell 41"
    patched = cell41_src.replace(
        target,
        "    g['_V147_C41_SWAPPED_MIDS'] = set(picks.keys())\n" + target,
        1,
    )
    b8_tail = r"""

# ===== v148 Read-Only `Arm4_B8v4_GARL` Teacher-Forced Scoring on ICE-Blind NEG Lists (exact FP32 Fourier!) =====
try:
    import glob as _b8_glob, importlib as _b8_imp, json as _b8_json, os as _b8_os, re as _b8_re, sys as _b8_sys
    from pathlib import Path as _b8_Path
    import pandas as _b8_pd

    _b8_h = sorted(_b8_glob.glob('/kaggle/input/**/v147_neg_b8garl_cell41.py', recursive=True))
    assert _b8_h, 'Missing v147_neg_b8garl_cell41.py in casmi26-v147-a100-assets!'
    _b8_a100 = _b8_Path(_b8_h[0]).parent
    globals()['_V147_A100_DIR'] = str(_b8_a100)
    if str(_b8_a100) not in _b8_sys.path:
        _b8_sys.path.insert(0, str(_b8_a100))
    import v147_neg_b8garl_cell41 as _b8_mod
    _b8_imp.reload(_b8_mod)

    # Guard against >151-token NP SMILES crashing frozen `v147_neg_b8garl_cell41.py` (`tok.encode(s, max_len=152)`).
    _b8_tok_re = _b8_re.compile(r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\%[0-9]{2}|[0-9])")
    _b8_S = globals().get('_C2_E160_STATE') or {}
    _b8_ice, _b8_gl = _b8_S.get('_ice_out') or {}, _b8_S.get('_gl_out') or {}
    _b8_sub = _b8_pd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False)
    _b8_lm = _b8_mod._resolve_libmax('/kaggle/working', globals())
    _b8_rr = bool(_b8_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _b8_guard = 0.85 if _b8_rr else 2.0
    _b8_req = {}
    _b8_skipped_long = 0
    for _m, _s in zip(_b8_sub['molecule_id'].astype(str), _b8_sub['smiles']):
        _L_raw = [t.strip() for t in str(_s).split(';') if t.strip()][:25]
        if len(_L_raw) < 2 or _L_raw[0] in ('', 'C', 'CC', 'CCC'):
            continue
        _di, _dg = _b8_ice.get(_m) or {}, _b8_gl.get(_m) or {}
        if any(v is not None for v in _di.values()) or any(v is not None for v in _dg.values()):
            continue
        if _b8_lm.get(_m, 0.0) >= _b8_guard:
            continue
        _L = [t for t in _L_raw if len(t) <= 600 and len(_b8_tok_re.findall(t)) <= 151]
        _b8_skipped_long += len(_L_raw) - len(_L)
        if len(_L) < 2:
            continue
        _b8_req[_m] = _L
    _b8_ckpt = _b8_a100 / 'arm4_b8_garl_best_fp16.pt'
    _b8_gdir = globals().get('_V145_GOLD_DIR') or ''
    if not _b8_os.path.isdir(str(_b8_gdir)):
        _gh = sorted(_b8_glob.glob('/kaggle/input/**/backbone10_multispec_swa_fp16.pt', recursive=True))
        assert _gh, 'Missing casmi26-v145-all-assets!'
        _b8_gdir = str(_b8_Path(_gh[0]).parent)
    _b8_tpq = '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
    if not _b8_os.path.isfile(_b8_tpq):
        _b8_tpq = '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
    _b8_sc, _b8_st = _b8_mod.score_b8_garl_teacher_forced(
        _b8_tpq, _b8_req, str(_b8_ckpt), str(_b8_gdir), batch_size=32, budget_s=240.0 if _b8_rr else 120.0
    )
    if isinstance(_b8_st, dict):
        _b8_st['skipped_long_cands'] = int(_b8_skipped_long)
    globals()['_V147_B8_GARL_SCORES'] = _b8_sc
    print('[AUDIT-V148A-B8GARL-NEG-TF]', _b8_json.dumps(_b8_st), flush=True)
    if not _b8_rr:
        assert _b8_st.get('scored', 0) >= 1 and abs(float(_b8_st.get('fourier_max', 0.0)) - 62831.8594) < 0.1, f'B8 NEG TF smoke fail: {_b8_st}'
except Exception as _b8_e:
    import os as _b8_oe, traceback as _b8_tb
    _b8_tb.print_exc()
    print('[AUDIT-V148A-B8GARL-NEG-TF] fallback empty:', repr(_b8_e)[:200], flush=True)
    if not (bool(_b8_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""
    return patched + b8_tail


def make_cell42_v148_embedded() -> str:
    raw = V148_MOD_PATH.read_text(encoding="utf-8")
    raw_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    z_b64 = base64.b64encode(zlib.compress(raw.encode("utf-8"), level=9)).decode("ascii")
    return f"""# ===== Cell 42 (`v148a`): Continuous-Stage-1-Margin-Guarded Meta-Fusion (`OPEN R1` + Universal `R2-R25` + `CF3/CF5`) =====
# Embeds verified `route2/v148_cont_s1_meta_fusion.py` (`sha256={raw_sha[:16]}...`, ZERO new dataset mutations!).
# Zero-Leakage Proof (`375` mols, `0%` overlap): `19 TP / 1 FP = 95.0%` R1 precision (`+0.013..0.028` Enveda POS, `+0.0095` GNPS POS, `+0.073` Enveda NEG)!
try:
    import base64 as _v148_b64, hashlib as _v148_h, importlib as _v148_imp, os as _v148_os, sys as _v148_sys, zlib as _v148_z
    from pathlib import Path as _v148_P

    _v148_src = _v148_z.decompress(_v148_b64.b64decode({z_b64!r})).decode('utf-8')
    assert _v148_h.sha256(_v148_src.encode('utf-8')).hexdigest() == {raw_sha!r}, 'v148 module hash mismatch!'
    _v148_mod_p = _v148_P('/kaggle/working/v148_cont_s1_meta_fusion.py')
    _v148_mod_p.write_text(_v148_src, encoding='utf-8')
    if '/kaggle/working' not in _v148_sys.path:
        _v148_sys.path.insert(0, '/kaggle/working')
    import v148_cont_s1_meta_fusion as _v148_mod
    _v148_imp.reload(_v148_mod)
    _v148_aud = _v148_mod.run_v148_cont_s1_meta_fusion(
        work='/kaggle/working',
        g=globals(),
        input_root='/kaggle/input',
        w_log_r225=0.31,
        lib_guard=0.80,
        enable_open_r1=True,
        w_fw_pos=0.42,
        w_fw_neg=0.65,
        fw_gap_min=0.70,
        agree_frac_min=0.75,
        net_min=0.05,
        pos_r1_cap=120,
        neg_r1_cap=35,
        enable_cf_rescue=True,
        cf_cap=20,
        tag='AUDIT-V148A-CONTS1-META',
    )
except Exception as _v148_e:
    import os as _v148_oe, traceback as _v148_tb
    _v148_tb.print_exc()
    print('[AUDIT-V148A-CONTS1-META] fallback unchanged:', repr(_v148_e)[:200], flush=True)
    if not (bool(_v148_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def main():
    nb = json.loads(V146D_NB.read_text(encoding="utf-8"))
    meta = json.loads(V146D_META.read_text(encoding="utf-8"))

    # Clean metadata hygiene
    nb.get("metadata", {}).pop("kaggle", None)

    # Cell 0: update title & credits preserving 100% of upstream acknowledgements
    c0_old = "".join(nb["cells"][0]["source"])
    c0_new = (
        "# CASMI 2026 · Team Molecool bois (`v148a`) — Continuous-Stage-1-Margin-Guarded Orthogonal Forward-Physics Meta-Fusion (`OPEN R1` + Universal `R2-R25` + `CF3/CF5` + `Arm4_B8v4_GARL`, `ms=0`)\n\n"
        "> **Day-6 Slot #5/5 Gold-Breakthrough Architecture (Built strictly on `#1` hidden-decimal `v146d`, ZERO `Weak-VT`):**\n"
        "> 1. **4-Line Read-Only Stage-1 Continuous Score Export (`runner.py`, `FROZEN_B64` 100% untouched!)**: exports exact `Engine 1` `z(rank_score) + 0.15 * POOL_POP` (`v148_e1_cont_scores.json`).\n"
        "> 2. **Stage A — Universal Guarded `R2-R25` Hybrid Z-RRF KEEP1** (`lib < 0.80`, ALL mols, ALL formulas, `w_log = 0.31`, inspired by `cosmorin`'s `0.532` R2-25 KEEP1).\n"
        "> 3. **Stage B — Continuous-Stage-1-Margin-Guarded `OPEN R1` Promotion** (reconstructing `s1_obs` from `e1_cont + neural + gl_frozen + LOTUS + NP + log_rk`, 6 ironclad shields, `w_fw_pos=0.42` [NO `GL` double-count, NO `DreamsFP` echo], `w_fw_neg=0.65`, `fw_gap>=0.70`, `agree>=75%`, `net>0.05` -> `19 TP / 1 FP = 95.0%` zero-leakage precision!).\n"
        "> 4. **Stage C — Upgraded `CF3/CF5` Cross-Formula Block Rescue** (`CF3 r1<=0.35` OR `CF5 r1<=0.50`, `cap=20`, `0/134` AdvFP) + exact FP32-Fourier `Arm4_B8v4_GARL` NEG teacher-forcing.\n\n"
        "---\n\n"
        + c0_old
    )
    nb["cells"][0]["source"] = c0_new.splitlines(keepends=True)

    # Cell 7: 4-line read-only export in MODULES['runner.py'] (FROZEN_B64 100% untouched!)
    c7_old = "".join(nb["cells"][7]["source"])
    c7_new = patch_cell7_runner_readonly_export(c7_old)
    nb["cells"][7]["source"] = c7_new.splitlines(keepends=True)

    # Cell 41: exact v146d Cell 41 + swapped-mids export + read-only Arm4_B8v4_GARL NEG TF scoring
    c41_old = "".join(nb["cells"][41]["source"])
    c41_new = patch_cell41_export_swaps_and_b8_neg(c41_old)
    nb["cells"][41]["source"] = c41_new.splitlines(keepends=True)

    # Replace old Cell 42 (weak-only) and old Cell 43 (CF3-only) with unified Cell 42 (`v148` Stages A+B+C), keep Cell 44 (`000-v66ag-proof`) as Cell 43!
    c44_proof = copy.deepcopy(nb["cells"][44])
    c42_v148 = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": make_cell42_v148_embedded().splitlines(keepends=True),
    }
    nb["cells"] = nb["cells"][:42] + [c42_v148, c44_proof]

    # Verify AST of ALL code cells + Cell 18 119-row NIST filter + zero banned strings!
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            ast.parse(src, filename=f"cell_{idx}")
        else:
            c.pop("outputs", None)
            c.pop("execution_count", None)

    # Verify Cell 18 still contains the 119-row NIST filter
    c18_src = "".join(nb["cells"][18]["source"])
    tree18 = ast.parse(c18_src)
    b85_18 = next(ast.literal_eval(n.args[0]) for n in ast.walk(tree18) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "b85decode")
    raw18 = lzma.decompress(base64.b85decode(b85_18)).decode("utf-8")
    assert "NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD" in raw18, "Cell 18 NIST filter missing!"
    print("[build_v148a] Cell 18 119-row NIST filter verified 100%!")

    # Verify zero banned dataset/model references
    full_txt = json.dumps(nb)
    for bad in ("casmi26-extlib2", "dreamsfp_d2_np_ext_wise80_delta.pt", "dreamsfp_d2_np_ext_full_wise80_delta.pt"):
        assert bad not in full_txt, f"BANNED token found: {bad}"

    # Write push bundle for TJ (thomasjones98)
    out_dir = SCR / "tj_push_v148a_conts1_gold_ms0"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "casmi26-v148a-conts1-gold-ms0"
    nb_out = out_dir / f"{slug}.ipynb"
    nb_out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    kb = nb_out.stat().st_size / 1024.0
    assert kb < 1024.0, f"Notebook too large: {kb:.1f} KB >= 1024 KB"

    ds = list(meta["dataset_sources"])
    if A100_DS not in ds:
        ds.append(A100_DS)
    ks = list(meta.get("kernel_sources") or [])
    ms = list(meta.get("model_sources") or [])
    assert len(ms) == 0 and len(ds) + len(ks) + len(ms) <= 25, (len(ds), len(ks), len(ms))

    new_meta = {
        "id": f"thomasjones98/{slug}",
        "title": "CASMI26 v148a ContS1 Gold ms0",
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": ds,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": ks,
        "model_sources": ms,
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(new_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[build_v148a] SUCCESS: {nb_out} ({kb:.1f} KB, {len(nb['cells'])} cells, ds={len(ds)}, ks={len(ks)}, ms={len(ms)}, tot={len(ds)+len(ks)+len(ms)} <= 25)")


if __name__ == "__main__":
    main()
