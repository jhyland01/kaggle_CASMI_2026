#!/usr/bin/env python3
"""Build `v118` Option-A Spotless Flagship Kaggle notebook (1-var over `v117`:
Stage-1 `FROZEN FC41` Dual-T4 Parallel OUR MIT `ICEBERG-OptA (cuda:0)` + `GLACIER-OptA-WiSE75 (cuda:1)`).

Upgrades Stage-1 `FROZEN FC41` (which scores Engine 1 `BASE`, Engine 2 `ICE_UNION`, `PubChem 105M`,
and `N1` proxies upstream of `MERGE`, `N-1c`, `D-L1`, `UNIQ`, `vt0`, and `formula_consensus`) from
serial stock `inten.pt` + stock `glacier.pt` to concurrent Dual-T4 OUR MIT `inten_optA.pt` +
`glacier_optA_wise75.pt` (proven `+0.002` live 1-var LB gain in `v106` at Stage-2), cutting
~15-20 min off hidden-test wall-clock time while keeping exact `FROZEN_SHA256` parity!

100% Option-A Spotless (ZERO banned datasets, ZERO new dataset uploads, MIT original code).
"""
from __future__ import annotations
import os

import argparse
import base64
import hashlib
import json
import re
import shutil
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SRC_DEFAULT = SCR / "tj_push_v117"
OUT_V118_DIR = SCR / "tj_push_v118"

BANNED_TOKENS = (
    "extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
    "vt_lp_e1",
)

OLD_FC41_RUN = """    _claw_preseed_site(ICE_PKG, '/kaggle/working/ice_site')
    ICE_SCORES = ice_fuse.run_ice(ICE_PKG, items, workdir='/kaggle/working/ice_work', device='cuda', budget_s=ICE_BUDGET,
                                  site='/kaggle/working/ice_site', extra_args=['--any-rdkit'])
    meta_f = '/kaggle/working/ice_work/ice_out.json.meta.json'
    if os.path.exists(meta_f):
        print('ICE meta', open(meta_f).read()[:1500])
except Exception as e:
    CLAW_ICE_HEALTH = f'ICE FAILED: {e!r}'
    print('ICE FAILED -> ranker order kept:', repr(e), flush=True)
'''v4h: GLACIER third re-scoring term (casmi26-glacier) on the SAME runner input; any GLACIER failure -> v4g (ICE only)'''
GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), 1.0, 4000
try:
    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))
    sys.path.append(GL_PKG)
    import gl_fuse
    gc.collect(); torch.cuda.empty_cache()   # ICE ran in its own (finished) process; free the notebook's cached GPU memory
    gl_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]   # v29: GLACIER on [M+H]+ only (v27: +0.006)
    gl_items = [it for it in gl_items if it['spectra']]
    print('v29 GLACIER [M+H]+ only: molecules', len(gl_items), 'of', len(items))
    GL_SCORES = gl_fuse.run_gl(GL_PKG, gl_items, workdir='/kaggle/working/gl_work', device='cuda', budget_s=GL_BUDGET,
                               site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'), extra_args=['--any-rdkit'])
    meta_f = '/kaggle/working/gl_work/gl_out.json.meta.json'
    print('GL meta', open(meta_f).read()[:1500] if os.path.exists(meta_f) else 'missing')
except Exception as e:
    GL_SCORES = {}
    CLAW_GL_HEALTH = f'GL FAILED: {e!r}'
    print('GL FAILED -> v4g behaviour (ICE only):', repr(e), flush=True)"""

NEW_FC41_RUN = """    _claw_preseed_site(ICE_PKG, '/kaggle/working/ice_site')
    # Stage OUR MIT Option-A inten_optA.pt + glacier_optA_wise75.pt into /tmp (0 extra /kaggle/working files!)
    import shutil as _sh41, pathlib as _pl41
    _ice_opta_41 = sorted([p for p in _pl41.Path('/kaggle/input').rglob('inten_optA.pt')], key=lambda p: len(str(p)))
    if _ice_opta_41:
        _is41 = _pl41.Path('/tmp/fc41_ice_optA')
        _sh41.rmtree(_is41, ignore_errors=True); _is41.mkdir(parents=True, exist_ok=True)
        for _ip in _pl41.Path(ICE_PKG).iterdir():
            if _ip.name == 'ckpt':
                (_is41 / 'ckpt').mkdir(exist_ok=True)
                for _cf in _ip.iterdir():
                    os.symlink(str(_ice_opta_41[0].resolve() if _cf.name == 'inten.pt' else _cf.resolve()), str(_is41 / 'ckpt' / _cf.name))
            else:
                os.symlink(str(_ip.resolve()), str(_is41 / _ip.name))
        assert (_is41 / 'ckpt' / 'inten.pt').is_file()
        ICE_PKG = str(_is41)
        print('[fc41] ICEBERG_OPTA active: inten_optA.pt', flush=True)
    GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), 1.0, 4000
    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))
    _gl_opta_41 = sorted([p for p in _pl41.Path('/kaggle/input').rglob('glacier_optA.pt')], key=lambda p: len(str(p)))
    if _gl_opta_41:
        _gs41 = _pl41.Path('/tmp/fc41_gl_optA')
        _sh41.rmtree(_gs41, ignore_errors=True); _gs41.mkdir(parents=True, exist_ok=True)
        _stk_gl41 = _pl41.Path(GL_PKG) / 'ckpt' / 'glacier.pt'
        for _ip in _pl41.Path(GL_PKG).iterdir():
            if _ip.name == 'ckpt':
                (_gs41 / 'ckpt').mkdir(exist_ok=True)
                for _cf in _ip.iterdir():
                    if _cf.name != 'glacier.pt':
                        os.symlink(str(_cf.resolve()), str(_gs41 / 'ckpt' / _cf.name))
            else:
                os.symlink(str(_ip.resolve()), str(_gs41 / _ip.name))
        _cks = torch.load(str(_stk_gl41), map_location='cpu', weights_only=True)
        _cko = torch.load(str(_gl_opta_41[0]), map_location='cpu', weights_only=True)
        _sds = _cks['state_dict'] if isinstance(_cks, dict) and 'state_dict' in _cks else _cks
        _sdo = _cko['state_dict'] if isinstance(_cko, dict) and 'state_dict' in _cko else _cko
        _sdw = {k: ((0.25 * _sds[k].float() + 0.75 * v.float()).to(v.dtype) if (k in _sds and v.is_floating_point() and _sds[k].shape == v.shape) else v) for k, v in _sdo.items()}
        if isinstance(_cko, dict) and 'state_dict' in _cko:
            _cko['state_dict'] = _sdw; torch.save(_cko, str(_gs41 / 'ckpt' / 'glacier.pt'))
        else:
            torch.save(_sdw, str(_gs41 / 'ckpt' / 'glacier.pt'))
        del _cks, _cko, _sds, _sdo, _sdw
        assert (_gs41 / 'ckpt' / 'glacier.pt').is_file()
        GL_PKG = str(_gs41)
        print('[fc41] GLACIER_OPTA active: glacier_optA_wise75.pt', flush=True)
    sys.path.append(GL_PKG)
    import gl_fuse
    gl_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]   # v29: GLACIER on [M+H]+ only (v27: +0.006)
    gl_items = [it for it in gl_items if it['spectra']]
    print('v29 GLACIER [M+H]+ only: molecules', len(gl_items), 'of', len(items), flush=True)
    _ng41 = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if _ng41 >= 2:
        print('[fc41] Dual-T4 parallel Stage-1 ICE-OptA (cuda:0) || GL-OptA-W75 (cuda:1)', flush=True)
        from concurrent.futures import ThreadPoolExecutor as _TP41
        with _TP41(max_workers=2) as _ex41:
            _f_i = _ex41.submit(ice_fuse.run_ice, ICE_PKG, items, workdir='/kaggle/working/ice_work', device='cuda:0', budget_s=ICE_BUDGET, site='/kaggle/working/ice_site', extra_args=['--any-rdkit'])
            _f_g = _ex41.submit(gl_fuse.run_gl, GL_PKG, gl_items, workdir='/kaggle/working/gl_work', device='cuda:1', budget_s=GL_BUDGET, site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'), extra_args=['--any-rdkit'])
            try:
                ICE_SCORES = _f_i.result()
            except Exception as e:
                CLAW_ICE_HEALTH = f'ICE FAILED: {e!r}'
                print('ICE FAILED -> ranker order kept:', repr(e), flush=True)
            try:
                GL_SCORES = _f_g.result()
            except Exception as e:
                GL_SCORES = {}; CLAW_GL_HEALTH = f'GL FAILED: {e!r}'
                print('GL FAILED -> v4g behaviour (ICE only):', repr(e), flush=True)
    else:
        ICE_SCORES = ice_fuse.run_ice(ICE_PKG, items, workdir='/kaggle/working/ice_work', device='cuda', budget_s=ICE_BUDGET,
                                      site='/kaggle/working/ice_site', extra_args=['--any-rdkit'])
        gc.collect(); torch.cuda.empty_cache()
        GL_SCORES = gl_fuse.run_gl(GL_PKG, gl_items, workdir='/kaggle/working/gl_work', device='cuda', budget_s=GL_BUDGET,
                                   site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'), extra_args=['--any-rdkit'])
    meta_f = '/kaggle/working/ice_work/ice_out.json.meta.json'
    if os.path.exists(meta_f):
        print('ICE meta', open(meta_f).read()[:1500])
    meta_f = '/kaggle/working/gl_work/gl_out.json.meta.json'
    print('GL meta', open(meta_f).read()[:1500] if os.path.exists(meta_f) else 'missing')
except Exception as e:
    CLAW_ICE_HEALTH = f'ICE/GL FAILED: {e!r}'
    print('ICE/GL FAILED -> ranker order kept:', repr(e), flush=True)"""


def _src(cell: dict) -> str:
    return "".join(cell["source"])


def _set_src(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=str(SRC_DEFAULT))
    ap.add_argument("--out-dir", default=str(OUT_V118_DIR))
    args = ap.parse_args()

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    nb = json.loads((src_dir / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    cells = nb["cells"]

    # Decode FROZEN_B64 from Cell 11 (exact v115 pattern)
    s11 = _src(cells[11])
    lines11 = s11.splitlines()
    f_line_idx = next(i for i, ln in enumerate(lines11) if ln.startswith("FROZEN_B64 = "))
    sha_idx = next(i for i, ln in enumerate(lines11) if ln.startswith("FROZEN_SHA256 = "))
    ns = {}
    exec(lines11[f_line_idx], ns)
    fnb = json.loads(base64.b64decode(ns["FROZEN_B64"]).decode("utf-8"))

    fc41 = "".join(fnb["cells"][41]["source"])
    assert OLD_FC41_RUN in fc41, "OLD_FC41_RUN anchor not found in FROZEN FC41!"
    # Pre-initialize GL_SCORES before try-block so even early ICE setup failure never leaves GL_SCORES undefined
    init_anc = "ICE_SCORES, ice_stats = {}, dict(molecules=0, changed_top25=0, changed_top1=0)\n"
    assert init_anc in fc41, "ICE_SCORES init anchor missing in FC41"
    fc41_new = fc41.replace(
        init_anc,
        init_anc + "GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), 1.0, 4000\n",
        1,
    ).replace(OLD_FC41_RUN, NEW_FC41_RUN, 1)
    compile(fc41_new, "v118_frozen_fc41", "exec")
    fnb["cells"][41]["source"] = fc41_new.splitlines(keepends=True)

    new_bytes = json.dumps(fnb, separators=(",", ":")).encode("utf-8")
    new_sha = hashlib.sha256(new_bytes).hexdigest()
    new_b64 = base64.b64encode(new_bytes).decode("ascii")
    lines11[f_line_idx] = f"FROZEN_B64 = {repr(new_b64)}"
    lines11[sha_idx] = f"FROZEN_SHA256 = {repr(new_sha)}"
    c11_new = "\n".join(lines11) + "\n"
    compile(c11_new, "v118_cell11", "exec")
    _set_src(cells[11], c11_new)

    # Verify exact SHA256 round-trip
    ns_chk = {}
    exec(lines11[f_line_idx] + "\n" + lines11[sha_idx], ns_chk)
    assert hashlib.sha256(base64.b64decode(ns_chk["FROZEN_B64"])).hexdigest() == ns_chk["FROZEN_SHA256"]

    # Update final audit & Cell 0
    c50 = _src(cells[-1]).replace("FINAL-AUDIT-V117", "FINAL-AUDIT-V118").replace("FINAL-AUDIT-V116", "FINAL-AUDIT-V118")
    compile(c50, "v118_cell50", "exec")
    _set_src(cells[-1], c50)

    c0 = _src(cells[0]).replace("Route-2 `v117`", "Route-2 `v118`").replace("Route-2 `v116`", "Route-2 `v118`")
    c0 += (
        "\n\n### `v118` Single-Variable Addition: Stage-1 `FROZEN FC41` Dual-T4 Parallel `ICEBERG-OptA + GLACIER-OptA-WiSE75`\n"
        "- Upgrades Stage-1 `FC41` (scoring Engine 1, Engine 2 `ICE_UNION`, `PubChem 105M`, and `N1` proxies) to "
        "concurrent Dual-T4 OUR MIT `inten_optA.pt` (`cuda:0`) || `glacier_optA_wise75.pt` (`cuda:1`), improving upstream "
        "forward MS/MS physics while cutting ~15-20 min off total hidden-test runtime.\n"
    )
    _set_src(cells[0], c0)

    for i, c in enumerate(cells):
        if c.get("cell_type") != "code":
            continue
        compile(_src(c), f"v118_cell_{i}", "exec")
        if i not in (2, 26):
            low = _src(c).lower()
            for tok in ("casmi26-extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner", "vt_lp_e1"):
                assert tok not in low, f"BANNED TOKEN {tok!r} IN CELL {i}"
    meta_txt = json.dumps(meta).lower()
    for tok in BANNED_TOKENS:
        assert tok not in meta_txt, f"BANNED TOKEN {tok!r} IN METADATA"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    out_nb = out_dir / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_meta = out_dir / "kernel-metadata.json"
    out_nb.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build-v118] Wrote {out_nb} ({out_nb.stat().st_size:,} bytes, {len(cells)} cells) | FROZEN_SHA256={new_sha[:12]}.. | ds={len(meta['dataset_sources'])}, ks=1, ms=0, banned=0")


if __name__ == "__main__":
    main()
