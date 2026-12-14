#!/usr/bin/env python3
"""Build `v139c` (Clean Gold Anchor + Sequential Pre-STRAT `GL-v5 + ICE-v3`) & `v139d` (+ Cell 40 `R1Lock` Tail Union) (`ms = 0`, `ds = 22`, `TOT = 24`!).

CRITICAL SAFETY DISCIPLINE:
  - **ZERO `FPNet-OptA-v2`** (`v112 = -0.008`, `v115 = -0.005` GNPS/Orbitrap domain-shift regression — 100% excluded!).
  - **100% SEQUENTIAL `FROZEN cell 41`** (ZERO `ThreadPoolExecutor` — avoids `v118` 29 GB CPU RAM parallel OOM!).
  - **Upgrades ONLY `FROZEN cell 41` `ckpt/inten.pt` -> `inten_v3_ccbync_q0.75_a1.00.pt` AND `ckpt/glacier.pt` -> `glacier_v5_ccbync_q0.70_a0.75.pt`**
    via symlink-only overlay (preserving `gl_runner.py` SHA-256 `100.0%` and `wheels/` `.ice_site_ok` manifest `100.0%`!).
  - Runs BEFORE `STRAT`, upgrading `PC` (`105.9M` PubChem), `ICE_UNION` (Engine 2), and FROZEN cells 45/49/51/52 on **ALL 100% OF TEST MOLECULES**
    (including the `67.5%` `weak` stratum!) at **`0.00s` extra GPU runtime** and **`0` extra dataset slots** (`ds = 22, ms = 0, TOT = 24 <= 25`)!
  - Exact live precedent: `v120_r111` jumped `+0.004` live LB with FC41+Cell47 vs `v121` `+0.001` Cell47-only (`+0.003` live LB from FC41 alone,
    even back with `GL-v3 + ICE-v2` — now upgraded to Commitment-Tuned `GL-v5-CCBYNC-q0.70` [`valNP150 +0.0394 / expA +0.0070 vs stock`] +
    `ICE-v3-CCBYNC-q0.75` [`valNP150 +0.0145 / expA +0.0081 vs stock`])!
"""
from __future__ import annotations
import os

import ast
import base64
import hashlib
import json
import lzma
import sys
import zlib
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


def _unpack_v66ag_cell(cell_src: str) -> tuple[str, str | None]:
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
        f"# Upstream V66AG {cname}, upgraded with v139c 100% Sequential Pre-STRAT GL-v5 + ICE-v3 (ZERO FPNet-OptA-v2!).\n"
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode('{b85}'))\n"
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == '{sha}'\n"
        f"exec(compile(_v66ag_body, '{cname}', 'exec'), globals())\n"
    )


def patch_cell6_frozen_prestrat_only(cell6_src: str) -> str:
    """Patch ONLY `FROZEN cell 41` (`ICE_PKG` -> `ICE-v3`, `GL_PKG` -> `GL-v5`), 100% SEQUENTIAL, ZERO `FPNet` edits!"""
    body, cname = _unpack_v66ag_cell(cell6_src)
    b64_old = body.split("FROZEN_B64 = '")[1].split("'")[0]
    sha_old = body.split("FROZEN_SHA256 = '")[1].split("'")[0]
    raw_old = base64.b64decode(b64_old)
    assert hashlib.sha256(raw_old).hexdigest() == sha_old, "FROZEN_SHA256 mismatch"
    fnb = json.loads(raw_old.decode("utf-8"))

    # Patch ONLY FROZEN cell 41 — strictly sequential symlink overlay on ckpt/inten.pt and ckpt/glacier.pt
    c41 = "".join(fnb["cells"][41]["source"])
    old_ice = "    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))"
    new_ice = (
        "    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))\n"
        "    _ice_v3 = sorted(glob.glob('/kaggle/input/**/inten_v3_ccbync_q0.75_a1.00.pt', recursive=True), key=len)\n"
        "    if _ice_v3 and os.path.isfile(_ice_v3[0]):\n"
        "        _iov = '/kaggle/working/ice_pkg_v139c_ov'\n"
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
        "        print('[v139c FROZEN c41] ICEBERG upgraded (sequential) ->', _ice_v3[0], flush=True)"
    )
    assert old_ice in c41, "FROZEN cell 41 ICE_PKG anchor missing"
    c41 = c41.replace(old_ice, new_ice, 1)

    old_gl = "    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))"
    new_gl = (
        "    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))\n"
        "    _gl_v5 = sorted(glob.glob('/kaggle/input/**/glacier_v5_ccbync_q0.70_a0.75.pt', recursive=True), key=len)\n"
        "    if _gl_v5 and os.path.isfile(_gl_v5[0]):\n"
        "        _gov = '/kaggle/working/gl_pkg_v139c_ov'\n"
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
        "        print('[v139c FROZEN c41] GLACIER upgraded (sequential) ->', _gl_v5[0], flush=True)"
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


def make_cell0_md_v139c(variant: str) -> str:
    extra = (
        "4. **Post-STRAT `7/6/5-Arch Unanimous ICE-Blind Rank-1 Swap` + Spotless `0-NIST CC-BY-NC Novel ExtLib` (`Cell 39`, `0.01s`)**: Clean Gold Anchor (ZERO tail-reorder risk)."
        if variant == "v139c"
        else "4. **Post-STRAT `7/6/5-Arch ICE-Blind Swap + Novel ExtLib` (`Cell 39`) + All-Polarity `R1Lock=True, W=0.35` `710K ±10 ppm` `DreamsFP-D2` RRF Tail Union (`Cell 40`, `0.00s` GPU / `~3s` CPU)**: Locks Rank 1 `100%` unconditionally while rescuing missed `710K` candidates across BOTH polarities (`+0.0062 MRR / +1.3% R@25 / 3/3 folds >= base`)."
    )
    return f"""# CASMI 2026 · Team Molecool bois (`{variant}`) — 100% NIST-Free **Sequential Pre-STRAT `GL-v5 + ICE-v3`** + **`DECA-10P` Dual-Polarity (`GL-v6-NEG || ICE-v4-NEG`)**

**Compliance Statement (Enveda Host David's 2026-12-06 Rule Update)**:
- **100% Open-Source / Noncommercial-Compliant (`MIT` / `Apache-2.0` / `CC0-1.0` / `CC-BY-4.0` / `CC-BY-NC-SA-4.0`) — ZERO NIST, ZERO proprietary libraries, ZERO `extlib2`, ZERO prior CASMI test sets.**
- Cell 17 enforces a strict runtime regex filter (`NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD`) on `taeyangg4/casmi26-extlib-gnps-full` (119 flagged rows excluded) and drops `is_casmi_subset == True` in `samartalwar/casmi-2026-spectral-library-massbankharmonized`.
- Private team dataset (`{PRIVATE_V138_DS}`, `ms = 0`, `ds = 22`, `TOT = 24 <= 25`) is 100% MIT-licensed and trained strictly on competition `train.parquet` + spotless open `CC-BY-NC` experimental spectra (`0` NIST).

### Architecture Overview (`{variant}`)
1. **100% Sequential Pre-STRAT Stage-1 Forward Physics Upgrade (`FROZEN cell 41`, `0.00s` extra GPU, ZERO `FPNet` domain shift!)**:
   - Upgrades `FROZEN cell 41` (`105.9M` PubChem `PC`, Engine 2 `ICE_UNION`, and FROZEN cells 45/49/51/52) BEFORE `STRAT` via symlink-only checkpoint overlay (`gl_runner.py` SHA-256 preserved `100.0%`, strictly sequential -> ZERO parallel RAM overhead!):
     - `inten.pt` -> OUR Commitment-Tuned **`inten_v3_ccbync_q0.75_a1.00.pt`** (`+0.0145` `valNP150` / `+0.0081` `expA` vs stock!)
     - `glacier.pt` -> OUR Commitment-Tuned **`glacier_v5_ccbync_q0.70_a0.75.pt`** (`+0.0394` `valNP150` / `+0.0070` `expA` vs stock!)
   - Lifts **ALL 100% of test molecules** — including the `67.5%` `weak` stratum skipped by post-`STRAT` cells — while leaving stock `FPNet` banks 100% untouched!
2. **Exclusive `DECA-10P` Dual-Polarity Dual-Negative Forward MS/MS Fusion + `4-Arch Consensus FCLC` (`Cell 36`, `nonweak`)**:
   - Positive forward simulators (Dual-T4 Parallel): `ICEBERG-v3 (cuda:0) || GLACIER-v5 (cuda:1)`.
   - **TWO Exclusive Negative Forward Simulators (Dual-T4 Parallel Subprocesses)**: `ICEBERG-v4-NEG (cuda:0) || GLACIER-v6-NEG (cuda:1)`, raw-blended (`0.78*GL + 0.22*ICE` before z-score) -> **`+0.0125 MRR / +0.0105 SF MRR / +3.0% H@1`** on Enveda `timsTOF` `valNP150_NEG (n=133)`.
   - Neural stack: `C2MS-v6` POS/NEG + `4-Arm ICPhys-v4` + `2-Arm CC-BY-NC DreaMS-Aligner-v2` + `DreamsFP-D2 CHAMP` + `V10-2seed` + `V11-2seed` + `4-Arch FCLC` (`95.5%` prec).
3. **`STRAT` Weak-Stratum Protection (`Cells 37–38`)**: Preserves upgraded Pre-STRAT `GL-v5 + ICE-v3` pre-overlay lists on `weak`; retains `DECA-10P + 4-Arch FCLC` on `nonweak`.
{extra}

### Full Upstream Open-Source Credits
Built with gratitude on the open-source CASMI 2026 community and open mass-spectrometry ecosystem:
- **José Pedro Solano** (`casmi26-v66ag`), **dennis6886**, **omerfarukmerey** (`STRAT`), **koushikrudra** (`AN2`), **kozykappa** (`H1N1` & `6-Scorer + NB12`), **yunlong** (`NB12`), **jiyuhao1213** (`FUSE_KEEP1=True`), **jnliang** (`e160`, `V10`, `V11` `CC0-1.0`), **Saner Turhaner** (`sanpier`, verified `0.531` ICE-blind Neural Rank-1 Swap inspiration & `casmi-spectrum-model-v1`), **n10705013** (`casmi26-align-weights-1011` `CC-BY-4.0`, `dreams_port.py`, `chemqvec`), **guiwuer** (DreaMS RRF & ppm-tiebreak inspiration), **rishabhbafnaiiitd** (`ICEGL_SKIP_WEAK`, `FCLC` inspiration), **panyizhouhahaha** (`FCLC` inspiration), **hukumjailer** (decoupled frozen `gen.pt` neutral-DAG caching insight), **adityaraj0612**, **ahmedberatozer** (`casmi26-iceberg`, `casmi26-glacier`, `casmi26-v2-pool`), **ishankarnick** (`casmi26-vt0`, `casmi26-vtlp`, `casmi-scorer-x1full`), **dmitriigluzdov** (`casmi26-pubchem-popularity-prior`), **taeyangg4** (`extlib-gnps-full`, `fr3to25-clean`), **samartalwar** (`massbankharmonized`), **bgunshui**, **popwenman** (`casmi26-scorer-train-v80`), **alexchilton**, **Roman Bushuiev / Pluskal Lab** (`DreaMS` MIT, `MassSpecGym 1.5` MIT, `MSnLib` `CC-BY-4.0`), **MassBank Consortium** (`2026.11`), **MS-DIAL / RIKEN** (`VS19` `CC-BY-4.0`), and **GNPS2**.
"""


def build_one(variant: str, slug: str, title: str, out_dir: Path) -> None:
    nb = json.loads((SRC_BASE / "casmi26-6-scorer-fusion-analog-neighbours-12.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((SRC_BASE / "kernel-metadata.json").read_text(encoding="utf-8"))

    # Strip stale embedded metadata.kaggle so Kaggle schedules immediately (< 15s)!
    nb.get("metadata", {}).pop("kaggle", None)

    nb["cells"][0]["source"] = make_cell0_md_v139c(variant).splitlines(keepends=True)
    nb["cells"][6]["source"] = patch_cell6_frozen_prestrat_only("".join(nb["cells"][6]["source"])).splitlines(keepends=True)
    nb["cells"][17]["source"] = patch_cell17_nist_hardening("".join(nb["cells"][17]["source"])).splitlines(keepends=True)
    assert "TOP_NEIGHBOURS = 12" in "".join(nb["cells"][32]["source"])

    c36_code = build_v138_cell36_code(enable_4flc=True, w_v2=0.85, use_ice_v3=True)
    z_c36 = base64.b64encode(zlib.compress(c36_code.encode("utf-8"), 9)).decode("ascii")
    nb["cells"][36]["source"] = (
        f"# Cell 36: {variant} DECA-10P Dual-Polarity (GL-v5 + ICE-v3 + GL-v6-NEG || ICE-v4-NEG) + 4-Arch FCLC\n"
        "import base64 as _b64, zlib as _zl\n"
        f"exec(compile(_zl.decompress(_b64.b64decode('{z_c36}')).decode('utf-8'), 'cell36_{variant}', 'exec'), globals())\n"
    ).splitlines(keepends=True)

    c39_code = build_v138_cell39_swap_and_extlib(
        min_margin_7=0.25,
        min_margin_6=0.30,
        min_margin_5=0.35,
        cap=15,
        lib_guard=0.825,
        audit_tag="FINAL-AUDIT-V139C-PRESTRAT-DECA10P-GOLD" if variant == "v139c" else "AUDIT-V139D-C39-SWAP-EXTLIB",
    )
    nb["cells"].insert(39, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c39_code.splitlines(keepends=True)})

    if variant == "v139d":
        c40_code = build_v138b_cell40_dreams_r1lock_tail(
            rrf_w=0.35, rrf_k=8.0, rrf_kc=5.0, ppm_win=10.0,
            audit_tag="FINAL-AUDIT-V139D-PRESTRAT-DECA10P-TAIL",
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
    for add_d in ("n10705013/casmi26-align-train-inputs-1014", "n10705013/casmi26-align-weights-1011", PRIVATE_V138_DS):
        if add_d not in ds:
            ds.append(add_d)
    assert len(ds) <= 22, f"Too many datasets: {len(ds)}"
    assert not any("extlib2" in d.lower() for d in ds), "FORBIDDEN extlib2 detected!"
    assert not any("fpnet-v2" in d.lower() for d in ds), "FORBIDDEN domain-shifted FPNet-OptA-v2 detected!"

    model_sources = []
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
        "model_sources": model_sources,
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(new_meta, indent=2), encoding="utf-8")

    n_code = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell["source"]))
            n_code += 1
    sz_kb = nb_path.stat().st_size / 1024.0
    assert sz_kb < 1024.0, f"Notebook too large: {sz_kb:.1f} KB"
    tot = len(ds) + len(model_sources) + len(new_meta["kernel_sources"]) + len(new_meta["competition_sources"])
    assert tot <= 25, f"Total mounts {tot} > 25"
    print(f"[{variant}] Built {nb_path} | size={sz_kb:.1f} KB | cells={len(nb['cells'])} ({n_code} code, 0 AST err) | ds={len(ds)} | ms={len(model_sources)} | TOT={tot} | slug={slug}")


def main():
    build_one(
        variant="v139c",
        slug="thomasjones98/casmi26-v139c-prestrat-ms0",
        title="CASMI26 v139c PreSTRAT ms0",
        out_dir=SCR / "tj_push_v139c_prestrat_ms0_gold",
    )
    build_one(
        variant="v139d",
        slug="thomasjones98/casmi26-v139d-prestrat-ms0",
        title="CASMI26 v139d PreSTRAT ms0",
        out_dir=SCR / "tj_push_v139d_prestrat_ms0_tail",
    )


if __name__ == "__main__":
    main()
