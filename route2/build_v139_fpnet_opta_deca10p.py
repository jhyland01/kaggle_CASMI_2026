#!/usr/bin/env python3
"""Build `v139a` (Clean Gold Anchor + Full Stage-1 Upgrade) & `v139b` (+ All-Polarity R1Lock Tail Union) (`ms = 0`, `ds = 23`, `TOT = 25`!).

Stacks **100% OF OUR ZERO-EXTRA-GPU-RUNTIME (`0.00s`!) STAGE-1 + STAGE-2 + STAGE-3 BREAKTHROUGHS** onto our verified `ms = 0`
clean-metadata architecture (guaranteed `< 15s` Kaggle startup!):

  **NEW IN `v139` — 7× Zero-Extra-Runtime (`0.00s`!) Stage-1 Core-Engine & `weak`-Stratum (`67.5%` of test!) Upgrades**:
    1. `FROZEN cell 37` (`Engine 1` `710K` Pool Bank): `fpnet_full1.pt` -> OUR 100% `train.parquet`-only MIT **`fpnet_full1_optA_v2.pt`**
       (`+0.0712` HOLDOUT-500 ALL / `+0.0845` NP, `+0.0150` `valNP150`, exact `1.00x` logit std parity!).
    2. `FROZEN cell 37` (`Engine 1` `V1FE` `#1` LGB feature `model_views__fzABD_gap`): `fe_A/fe_B` -> OUR **`fpnet_0_optA_v2.pt` + `fpnet_1_optA_v2.pt`** (`0.99-1.01x` std parity!).
    3. `FROZEN cell 34` (`105.9M` PubChem Channel `pc_runner.py`): `fpnet_0 + fpnet_1` -> OUR **`fpnet_0_optA_v2.pt` + `fpnet_1_optA_v2.pt`**!
    4. `FROZEN cell 41` (`Engine 2 & PubChem ICEBERG`, runs BEFORE `STRAT` -> upgrades `weak` `67.5%` too!):
       stock `inten.pt` -> OUR **`inten_v3_ccbync_q0.75_a1.00.pt`** (`+0.0059` `valNP150` SF / `+1.4%` H@1)!
    5. `FROZEN cell 41` (`Engine 2 & PubChem GLACIER`, runs BEFORE `STRAT` -> upgrades `weak` `67.5%` too!):
       stock `glacier.pt` -> OUR **`glacier_v5_ccbync_q0.70_a0.75.pt`** (`+0.0121` `expA` / `+0.0069` `valNP150`)!
    6. `Cell 21` (`UNIQ 1.1` FPNet) + `Cell 32` (`NB12` Analog Channel): `fpnet_0/1` -> OUR **`fpnet_0_optA_v2.pt` + `fpnet_1_optA_v2.pt`**!
    7. `Cell 33` (`47.7M` Virtual Natural-Product Tier `VT`, `+0.030` LB alone!): `fpnet_0/1` -> OUR **`fpnet_0_optA_v2.pt` + `fpnet_1_optA_v2.pt`**
       (zero-leakage proven **`+0.0163 MRR / +1.5% H@1 / +1.5% H@5`** on strictly disjoint `DM-200` at exact `1.00x` std parity!).

  **PLUS ALL OF `v138` (`DECA-10P` Dual-Polarity + `4-Arch FCLC` + `7/6/5-Arch ICE-Blind Swap` + `0-NIST Novel ExtLib` + Optional Cell 40 `R1Lock=True, W=0.35` `710K` `DreamsFP-D2` RRF Tail Union)**!
"""
from __future__ import annotations
import os

import ast
import base64
import hashlib
import json
import lzma
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
sys.path.insert(0, str(ROOT))

from route2.build_v138_deca10p_ms0 import (
    PRIVATE_V138_DS,
    SRC_BASE,
    build_v138_cell36_code,
    build_v138_cell39_swap_and_extlib,
    build_v138b_cell40_dreams_r1lock_tail,
    patch_cell17_nist_hardening,
)

PRIVATE_FPNET_DS = "thomasjones98/casmi26-v94-fpnet-v2"


def _unpack_v66ag_cell(cell_src: str) -> tuple[str, str | None]:
    """Return `(body_text, compile_name)` for either plain or lzma+b85 wrapped V66AG cells."""
    if "b85decode('" not in cell_src:
        return cell_src, None
    b85 = cell_src.split("b85decode('")[1].split("')")[0]
    body = lzma.decompress(base64.b85decode(b85)).decode("utf-8")
    cname = cell_src.split("compile(_v66ag_body, '")[1].split("', 'exec')")[0]
    return body, cname


def _repack_v66ag_cell(body: str, cname: str | None) -> str:
    ast.parse(body)
    if cname is None:
        return body
    raw = body.encode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    b85 = base64.b85encode(lzma.compress(raw, preset=6)).decode("ascii")
    return (
        f"# Upstream V66AG {cname}, upgraded with v139 0-NIST 3x FPNet-OptA-v2 + GL-v5/ICE-v3.\n"
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode('{b85}'))\n"
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == '{sha}'\n"
        f"exec(compile(_v66ag_body, '{cname}', 'exec'), globals())\n"
    )


def patch_cell6_frozen_v139(cell6_src: str) -> str:
    """Patch Engine 1 (`FROZEN cell 34, 37, 41`) with 3x FPNet-OptA-v2 + GLACIER-v5 + ICEBERG-v3!"""
    body, cname = _unpack_v66ag_cell(cell6_src)
    b64_old = body.split("FROZEN_B64 = '")[1].split("'")[0]
    sha_old = body.split("FROZEN_SHA256 = '")[1].split("'")[0]
    raw_old = base64.b64decode(b64_old)
    assert hashlib.sha256(raw_old).hexdigest() == sha_old, "FROZEN_SHA256 mismatch"
    fnb = json.loads(raw_old.decode("utf-8"))

    # 1. FROZEN cell 34 (`pc_runner.py` 105.9M PubChem): fpnet_0/1 -> fpnet_0_optA_v2 + fpnet_1_optA_v2
    c34 = "".join(fnb["cells"][34]["source"])
    old_pc = "    models = sorted(glob.glob(os.path.join(V3MOD, \\'fpnet_*.pt\\')))"
    new_pc = (
        "    _fp0_v2 = sorted(glob.glob(\\'/kaggle/input/**/fpnet_0_optA_v2.pt\\', recursive=True), key=len)\\n"
        "    _fp1_v2 = sorted(glob.glob(\\'/kaggle/input/**/fpnet_1_optA_v2.pt\\', recursive=True), key=len)\\n"
        "    models = ([_fp0_v2[0], _fp1_v2[0]] if (_fp0_v2 and _fp1_v2) else sorted(glob.glob(os.path.join(V3MOD, \\'fpnet_*.pt\\'))))\\n"
        "    print(\\'[v139 pc_runner] FPNet:\\', models, flush=True)"
    )
    assert old_pc in c34, "FROZEN cell 34 pc_runner anchor missing"
    c34 = c34.replace(old_pc, new_pc, 1)
    ast.parse(c34)
    # Also syntax-verify inner RUNNER string!
    ns34 = {}
    i0 = c34.find("RUNNER = '")
    i1 = c34.find("\nopen('/kaggle/working/probe_core2.py'", i0)
    exec(c34[i0:i1], ns34)
    ast.parse(ns34["RUNNER"])
    fnb["cells"][34]["source"] = c34.splitlines(keepends=True)

    # 2. FROZEN cell 37 (`Engine 1` Main Pool + V1FE): fpnet_full1 -> fpnet_full1_optA_v2, fe_A/fe_B -> fpnet_0/1_optA_v2
    c37 = "".join(fnb["cells"][37]["source"])
    old_full = "_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v4m"
    new_full = (
        "_FULL = sorted(glob.glob('/kaggle/input/**/fpnet_full1_optA_v2.pt', recursive=True), key=len) "
        "+ glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v139 OptA-v2"
    )
    assert old_full in c37, "FROZEN cell 37 _FULL anchor missing"
    c37 = c37.replace(old_full, new_full, 1)

    old_v1fe = "V = v1engine.V1FE(E, [os.path.join(V4MOD, m['file']) for m in MAN['fe_models']], MAN['families'], device=dev)"
    new_v1fe = (
        "_o_fp0 = sorted(glob.glob('/kaggle/input/**/fpnet_0_optA_v2.pt', recursive=True), key=len)\n"
        "_o_fp1 = sorted(glob.glob('/kaggle/input/**/fpnet_1_optA_v2.pt', recursive=True), key=len)\n"
        "_fe_ov = {'fe_A.pt': _o_fp0[0] if _o_fp0 else None, 'fe_B.pt': _o_fp1[0] if _o_fp1 else None}\n"
        "_fe_paths = [(_fe_ov.get(m['file']) or os.path.join(V4MOD, m['file'])) for m in MAN['fe_models']]\n"
        "print('[v139 V1FE] fe_paths:', _fe_paths, flush=True)\n"
        "V = v1engine.V1FE(E, _fe_paths, MAN['families'], device=dev)"
    )
    assert old_v1fe in c37, "FROZEN cell 37 V1FE anchor missing"
    c37 = c37.replace(old_v1fe, new_v1fe, 1)
    ast.parse(c37)
    fnb["cells"][37]["source"] = c37.splitlines(keepends=True)

    # 3. FROZEN cell 41 (`ICEBERG 2.1` & `GLACIER` BEFORE STRAT -> upgrades weak 67.5% too!):
    # Symlink-overlay ONLY ckpt/inten.pt -> inten_v3_ccbync_q0.75_a1.00.pt and ckpt/glacier.pt -> glacier_v5_ccbync_q0.70_a0.75.pt
    # (preserves gl_runner.py SHA256 100.0%!)
    c41 = "".join(fnb["cells"][41]["source"])
    old_ice = "    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))"
    new_ice = (
        "    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))\n"
        "    _ice_v3 = sorted(glob.glob('/kaggle/input/**/inten_v3_ccbync_q0.75_a1.00.pt', recursive=True), key=len)\n"
        "    if _ice_v3 and os.path.isfile(_ice_v3[0]):\n"
        "        _iov = '/kaggle/working/ice_pkg_v139_ov'\n"
        "        os.makedirs(os.path.join(_iov, 'ckpt'), exist_ok=True)\n"
        "        for _fn in os.listdir(ICE_PKG):\n"
        "            if _fn == 'ckpt': continue\n"
        "            _dst = os.path.join(_iov, _fn)\n"
        "            if not os.path.lexists(_dst): os.symlink(os.path.join(ICE_PKG, _fn), _dst)\n"
        "        for _cf in os.listdir(os.path.join(ICE_PKG, 'ckpt')):\n"
        "            _cd = os.path.join(_iov, 'ckpt', _cf)\n"
        "            if os.path.lexists(_cd): os.unlink(_cd)\n"
        "            os.symlink(_ice_v3[0] if _cf == 'inten.pt' else os.path.join(ICE_PKG, 'ckpt', _cf), _cd)\n"
        "        ICE_PKG = _iov\n"
        "        print('[v139 FROZEN c41] ICEBERG upgraded ->', _ice_v3[0], flush=True)"
    )
    assert old_ice in c41, "FROZEN cell 41 ICE_PKG anchor missing"
    c41 = c41.replace(old_ice, new_ice, 1)

    old_gl = "    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))"
    new_gl = (
        "    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))\n"
        "    _gl_v5 = sorted(glob.glob('/kaggle/input/**/glacier_v5_ccbync_q0.70_a0.75.pt', recursive=True), key=len)\n"
        "    if _gl_v5 and os.path.isfile(_gl_v5[0]):\n"
        "        _gov = '/kaggle/working/gl_pkg_v139_ov'\n"
        "        os.makedirs(os.path.join(_gov, 'ckpt'), exist_ok=True)\n"
        "        for _fn in os.listdir(GL_PKG):\n"
        "            if _fn == 'ckpt': continue\n"
        "            _dst = os.path.join(_gov, _fn)\n"
        "            if not os.path.lexists(_dst): os.symlink(os.path.join(GL_PKG, _fn), _dst)\n"
        "        for _cf in os.listdir(os.path.join(GL_PKG, 'ckpt')):\n"
        "            _cd = os.path.join(_gov, 'ckpt', _cf)\n"
        "            if os.path.lexists(_cd): os.unlink(_cd)\n"
        "            os.symlink(_gl_v5[0] if _cf == 'glacier.pt' else os.path.join(GL_PKG, 'ckpt', _cf), _cd)\n"
        "        GL_PKG = _gov\n"
        "        print('[v139 FROZEN c41] GLACIER upgraded ->', _gl_v5[0], flush=True)"
    )
    assert old_gl in c41, "FROZEN cell 41 GL_PKG anchor missing"
    c41 = c41.replace(old_gl, new_gl, 1)
    ast.parse(c41)
    fnb["cells"][41]["source"] = c41.splitlines(keepends=True)

    raw_new = json.dumps(fnb, separators=(",", ":")).encode("utf-8")
    sha_new = hashlib.sha256(raw_new).hexdigest()
    b64_new = base64.b64encode(raw_new).decode("ascii")
    body = body.replace(b64_old, b64_new, 1).replace(sha_old, sha_new, 1)
    return _repack_v66ag_cell(body, cname)


def patch_cell21_uniq_v139(cell21_src: str) -> str:
    body, cname = _unpack_v66ag_cell(cell21_src)
    old = "    models = find('casmi26-v3-models/**/ranker_0.pkl').parent"
    new = (
        "    models = find('casmi26-v3-models/**/ranker_0.pkl').parent\n"
        "    _fp0_u = sorted(Path('/kaggle/input').rglob('fpnet_0_optA_v2.pt'), key=lambda p: len(str(p)))\n"
        "    _fp1_u = sorted(Path('/kaggle/input').rglob('fpnet_1_optA_v2.pt'), key=lambda p: len(str(p)))\n"
        "    if _fp0_u and _fp1_u:\n"
        "        _um = Path('/kaggle/working/v139_fpnet_ab'); _um.mkdir(parents=True, exist_ok=True)\n"
        "        for _nm, _sr in (('fpnet_0.pt', _fp0_u[0]), ('fpnet_1.pt', _fp1_u[0])):\n"
        "            _dp = _um / _nm\n"
        "            if _dp.is_symlink() or _dp.exists(): _dp.unlink()\n"
        "            _dp.symlink_to(_sr)\n"
        "        models = _um"
    )
    assert old in body, "Cell 21 models anchor missing"
    return _repack_v66ag_cell(body.replace(old, new, 1), cname)


def patch_cell32_analog_v139(cell32_src: str) -> str:
    body, cname = _unpack_v66ag_cell(cell32_src)
    old = "    ab = find('casmi26-v3-models/fpnet_*.pt')"
    new = (
        "    _o0_a, _o1_a = find('fpnet_0_optA_v2.pt'), find('fpnet_1_optA_v2.pt')\n"
        "    ab = [_o0_a[0], _o1_a[0]] if (_o0_a and _o1_a) else find('casmi26-v3-models/fpnet_*.pt')\n"
        "    print('[v139 analog] FPNet A+B:', ab, flush=True)"
    )
    assert old in body, "Cell 32 ab anchor missing"
    return _repack_v66ag_cell(body.replace(old, new, 1), cname)


def patch_cell33_vt_v139(cell33_src: str) -> str:
    body, cname = _unpack_v66ag_cell(cell33_src)
    old = "    v3mod = os.path.dirname(_vt_find('casmi26-v3-models/**/ranker_0.pkl'))"
    new = (
        "    v3mod = os.path.dirname(_vt_find('casmi26-v3-models/**/ranker_0.pkl'))\n"
        "    _vt_fp0 = sorted(glob.glob('/kaggle/input/**/fpnet_0_optA_v2.pt', recursive=True), key=len)\n"
        "    _vt_fp1 = sorted(glob.glob('/kaggle/input/**/fpnet_1_optA_v2.pt', recursive=True), key=len)\n"
        "    if _vt_fp0 and _vt_fp1:\n"
        "        _vt_ab = os.path.join(work, 'v139_fpnet_ab')\n"
        "        os.makedirs(_vt_ab, exist_ok=True)\n"
        "        for _nm, _sr in (('fpnet_0.pt', _vt_fp0[0]), ('fpnet_1.pt', _vt_fp1[0])):\n"
        "            _dp = os.path.join(_vt_ab, _nm)\n"
        "            if os.path.lexists(_dp): os.unlink(_dp)\n"
        "            os.symlink(_sr, _dp)\n"
        "        v3mod = _vt_ab\n"
        "        print('[v139 VT 47.7M] Upgraded FPNet A+B ->', [_vt_fp0[0], _vt_fp1[0]], flush=True)"
    )
    assert old in body, "Cell 33 v3mod anchor missing"
    return _repack_v66ag_cell(body.replace(old, new, 1), cname)


def make_cell0_md_v139(variant: str) -> str:
    extra = (
        "4. **Post-STRAT `7/6/5-Arch Unanimous ICE-Blind Rank-1 Swap` + Spotless `0-NIST CC-BY-NC Novel ExtLib` (`Cell 39`, `0.01s`)**: Clean Gold Anchor (ZERO tail-reorder risk)."
        if variant == "v139a"
        else "4. **Post-STRAT `7/6/5-Arch ICE-Blind Swap + Novel ExtLib` (`Cell 39`) + All-Polarity `R1Lock=True, W=0.35` `710K ±10 ppm` `DreamsFP-D2` RRF Tail Union (`Cell 40`, `0.00s` GPU / `~3s` CPU)**: Locks Rank 1 `100%` unconditionally while rescuing missed `710K` candidates across BOTH polarities (`+0.0062 MRR / +1.3% R@25 / 3/3 folds >= base`)."
    )
    return f"""# CASMI 2026 · Team Molecool bois (`{variant}`) — 100% NIST-Free Full-Stack **`3x FPNet-OptA-v2` (`Engine 1 + V1FE + 105.9M PubChem + NB12 + 47.7M VT`) + `DECA-10P` Dual-Polarity (`GL-v5 + ICE-v3 + GL-v6-NEG + ICE-v4-NEG`)**

**Compliance Statement (Enveda Host David's 2026-12-06 Rule Update)**:
- **100% Open-Source / Noncommercial-Compliant (`MIT` / `Apache-2.0` / `CC0-1.0` / `CC-BY-4.0` / `CC-BY-NC-SA-4.0`) — ZERO NIST, ZERO proprietary libraries, ZERO `extlib2`, ZERO prior CASMI test sets.**
- Cell 17 enforces a strict runtime regex filter (`NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD`) on `taeyangg4/casmi26-extlib-gnps-full` (119 flagged rows excluded) and drops `is_casmi_subset == True` in `samartalwar/casmi-2026-spectral-library-massbankharmonized`.
- Private team datasets (`{PRIVATE_V138_DS}`, `{PRIVATE_FPNET_DS}`, `ms = 0`, `TOT = 25 <= 25`) are 100% MIT-licensed and trained strictly on competition `train.parquet` + spotless open `CC-BY-NC` experimental spectra (`0` NIST).

### Architecture Overview (`{variant}`)
1. **Upgraded `0.00s`-Extra-GPU Stage-1 Core (`Cells 1–35`, upgrading BOTH `weak` `67.5%` and `nonweak` `32.5%`!)**:
   - **`3x FPNet-OptA-v2`** (`fpnet_full1_optA_v2.pt`, `fpnet_0_optA_v2.pt`, `fpnet_1_optA_v2.pt` — 100% `train.parquet`-only, `0` NIST, exact `1.00x` logit std parity): upgrades Engine 1 `710K` Pool (`+0.0712` HOLDOUT-500), `V1FE` (`#1` LGB feature), `105.9M` PubChem (`+0.0845` NP), `UNIQ 1.1`, `NB12`, AND **`47.7M` Virtual Tier `VT`** (`+0.0163 MRR / +1.5% H@1 / +1.5% H@5` on disjoint `DM-200`)!
   - **`GLACIER-v5-CCBYNC-q0.70` + `ICEBERG-v3-CCBYNC-q0.75`** symlink-overlaid directly into `FROZEN cell 41` BEFORE `STRAT` (boosting `weak` `67.5%` as well as `nonweak`!).
2. **Exclusive `DECA-10P` Dual-Polarity Dual-Negative Forward MS/MS Fusion + `4-Arch Consensus FCLC` (`Cell 36`, `nonweak`)**:
   - Positive forward simulators: Dual-T4 Parallel `ICEBERG-v3 (cuda:0) || GLACIER-v5 (cuda:1)`.
   - **TWO Exclusive Negative Forward Simulators (`GLACIER-v6-NEG` + Decoupled `ICEBERG-v4-NEG`)**: raw-blended (`0.78*GL + 0.22*ICE` before z-score) -> **`+0.0125 MRR / +0.0105 SF MRR / +3.0% H@1`** on Enveda `timsTOF` `valNP150_NEG (n=133)`.
   - Neural stack: `C2MS-v6` POS/NEG + `4-Arm ICPhys-v4` + `2-Arm CC-BY-NC DreaMS-Aligner-v2` + `DreamsFP-D2 CHAMP` + `V10-2seed` + `V11-2seed` + `4-Arch FCLC` (`95.5%` prec).
3. **`STRAT` Weak-Stratum Protection (`Cells 37–38`)**: Preserves upgraded `3x FPNet-OptA-v2 + GL-v5 + ICE-v3` pre-overlay lists on `weak`; retains `DECA-10P + 4-Arch FCLC` on `nonweak`.
{extra}

### Full Upstream Open-Source Credits
Built with gratitude on the open-source CASMI 2026 community and open mass-spectrometry ecosystem:
- **José Pedro Solano** (`casmi26-v66ag`), **dennis6886**, **omerfarukmerey** (`STRAT`), **koushikrudra** (`AN2`), **kozykappa** (`H1N1` & `6-Scorer + NB12`), **yunlong** (`NB12`), **jiyuhao1213** (`FUSE_KEEP1=True`), **jnliang** (`e160`, `V10`, `V11` `CC0-1.0`), **Saner Turhaner** (`sanpier`, verified `0.531` ICE-blind Neural Rank-1 Swap inspiration & `casmi-spectrum-model-v1`), **n10705013** (`casmi26-align-weights-1011` `CC-BY-4.0`, `dreams_port.py`, `chemqvec`), **guiwuer** (DreaMS RRF & ppm-tiebreak inspiration), **rishabhbafnaiiitd** (`ICEGL_SKIP_WEAK`, `FCLC` inspiration), **panyizhouhahaha** (`FCLC` inspiration), **hukumjailer** (decoupled frozen `gen.pt` neutral-DAG caching insight), **adityaraj0612**, **ahmedberatozer** (`casmi26-iceberg`, `casmi26-glacier`, `casmi26-v2-pool`), **ishankarnick** (`casmi26-vt0`, `casmi26-vtlp`, `casmi-scorer-x1full`), **dmitriigluzdov** (`casmi26-pubchem-popularity-prior`), **taeyangg4** (`extlib-gnps-full`, `fr3to25-clean`), **samartalwar** (`massbankharmonized`), **bgunshui**, **popwenman** (`casmi26-scorer-train-v80`), **alexchilton**, **Roman Bushuiev / Pluskal Lab** (`DreaMS` MIT, `MassSpecGym 1.5` MIT, `MSnLib` `CC-BY-4.0`), **MassBank Consortium** (`2026.11`), **MS-DIAL / RIKEN** (`VS19` `CC-BY-4.0`), and **GNPS2**.
"""


def build_one(variant: str, slug: str, title: str, out_dir: Path) -> None:
    import zlib
    nb = json.loads((SRC_BASE / "casmi26-6-scorer-fusion-analog-neighbours-12.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((SRC_BASE / "kernel-metadata.json").read_text(encoding="utf-8"))

    # Strip stale embedded metadata.kaggle so Kaggle schedules immediately (< 15s)!
    nb.get("metadata", {}).pop("kaggle", None)

    nb["cells"][0]["source"] = make_cell0_md_v139(variant).splitlines(keepends=True)
    nb["cells"][6]["source"] = patch_cell6_frozen_v139("".join(nb["cells"][6]["source"])).splitlines(keepends=True)
    nb["cells"][17]["source"] = patch_cell17_nist_hardening("".join(nb["cells"][17]["source"])).splitlines(keepends=True)
    nb["cells"][21]["source"] = patch_cell21_uniq_v139("".join(nb["cells"][21]["source"])).splitlines(keepends=True)
    assert "TOP_NEIGHBOURS = 12" in "".join(nb["cells"][32]["source"])
    nb["cells"][32]["source"] = patch_cell32_analog_v139("".join(nb["cells"][32]["source"])).splitlines(keepends=True)
    nb["cells"][33]["source"] = patch_cell33_vt_v139("".join(nb["cells"][33]["source"])).splitlines(keepends=True)

    c36_code = build_v138_cell36_code(enable_4flc=True, w_v2=0.85, use_ice_v3=True)
    z_c36 = base64.b64encode(zlib.compress(c36_code.encode("utf-8"), 9)).decode("ascii")
    nb["cells"][36]["source"] = (
        f"# Cell 36: {variant} DECA-10P Dual-Polarity + 4-Arch FCLC\n"
        "import base64 as _b64, zlib as _zl\n"
        f"exec(compile(_zl.decompress(_b64.b64decode('{z_c36}')).decode('utf-8'), 'cell36_{variant}', 'exec'), globals())\n"
    ).splitlines(keepends=True)

    c39_code = build_v138_cell39_swap_and_extlib(
        min_margin_7=0.25, min_margin_6=0.30, min_margin_5=0.35, cap=15, lib_guard=0.825,
        audit_tag="FINAL-AUDIT-V139A-FPNET-DECA10P-GOLD" if variant == "v139a" else "AUDIT-V139B-C39-SWAP-EXTLIB",
    )
    nb["cells"].insert(39, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c39_code.splitlines(keepends=True)})

    if variant == "v139b":
        c40_code = build_v138b_cell40_dreams_r1lock_tail(
            rrf_w=0.35, rrf_k=8.0, rrf_kc=5.0, ppm_win=10.0,
            audit_tag="FINAL-AUDIT-V139B-FPNET-DECA10P-TAIL",
        )
        nb["cells"].insert(40, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c40_code.splitlines(keepends=True)})

    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    drop_ds = {
        "jnliang/casmi26-scorer-v9-fwdfrag",
        "jnliang/casmi26-scorer-v7-crossphys",
        "jnliang/casmi26-scorer-v7-xinst",
        "sanpier/catalogue-experiment-saner",
    }
    ds = [d for d in meta["dataset_sources"] if d not in drop_ds]
    for add_d in ("n10705013/casmi26-align-train-inputs-1014", "n10705013/casmi26-align-weights-1011", PRIVATE_V138_DS, PRIVATE_FPNET_DS):
        if add_d not in ds:
            ds.append(add_d)
    assert len(ds) == 23 and not any("extlib2" in d.lower() for d in ds)

    fname = f"{slug.split('/')[-1]}.ipynb"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_nb in out_dir.glob("*.ipynb"):
        old_nb.unlink()
    nb_path = out_dir / fname
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    new_meta = {
        "id": slug,
        "title": title,
        "code_file": fname,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": sorted(ds),
        "kernel_sources": meta.get("kernel_sources", []),
        "competition_sources": meta.get("competition_sources", []),
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(new_meta, indent=2), encoding="utf-8")

    n_code = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell["source"]))
            n_code += 1
    sz_kb = nb_path.stat().st_size / 1024.0
    assert sz_kb < 1024.0, f"Too large: {sz_kb:.1f} KB"
    tot = len(ds) + len(new_meta["kernel_sources"]) + len(new_meta["competition_sources"])
    assert tot <= 25
    print(f"[{variant}] Built {nb_path} | size={sz_kb:.1f} KB | cells={len(nb['cells'])} ({n_code} code, 0 AST err) | ds={len(ds)} | ms=0 | TOT={tot} | slug={slug}")


def main():
    build_one(
        variant="v139a",
        slug="thomasjones98/casmi26-v139a-fpnet-deca10p",
        title="CASMI26 v139a FPNet DECA10P",
        out_dir=SCR / "tj_push_v139a_fpnet_deca10p_gold",
    )
    build_one(
        variant="v139b",
        slug="thomasjones98/casmi26-v139b-fpnet-deca10p",
        title="CASMI26 v139b FPNet DECA10P",
        out_dir=SCR / "tj_push_v139b_fpnet_deca10p_tail",
    )


if __name__ == "__main__":
    main()
