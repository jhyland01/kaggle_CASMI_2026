#!/usr/bin/env python3
"""Read-Only Phase-B Kaggle Output Verifier for CASMI 2026 `v153a–e` Submissions.

Programmatically verifies every compliance, physics, De Novo court, Stage-D, V12+RRKM,
runtime, proof-hash, and `submission.csv` invariant on a fetched Kaggle kernel output
directory before approving any `v153a–e` commit for final submission.

Usage:
  ./.venv/bin/python \
    scratch/verify_v153_kaggle_output.py \
    --arm V153A --out_dir /path/to/fetched_out \
    --allow_r1 0 --use_v12_fusion 0 --use_stage_d 0 --expected_backbones 5
"""
from __future__ import annotations
import os

import argparse
import ast
import base64
import hashlib
import json
import lzma
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

EXPECTED_FROZEN_SHA256 = "d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88"
EXPECTED_PROOF_TAG = "1202-casmi-exact-v66ag-376615142"
EXPECTED_GATE_MODEL = "5fam_LR1_Elast_SVCRBF_RFd4_MLPBag5"
EXPECTED_ADDUCT_CHECK = {"[M+H]+": 1, "[M-H]-": 2, "[M+Na]+": 4}
EXPECTED_NIST_EXCLUDED_ROWS = 119
SCRATCH_ROOT = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))


class CheckCollector:
    def __init__(self) -> None:
        self.passed: List[str] = []
        self.failed: List[str] = []
        self.warnings: List[str] = []

    def check(self, cond: bool, name: str, detail: str = "") -> bool:
        msg = f"{name}: {detail}" if detail else name
        if cond:
            self.passed.append(msg)
            print(f"  [PASS] {msg}")
        else:
            self.failed.append(msg)
            print(f"  [FAIL] {msg}")
        return bool(cond)

    def warn(self, name: str, detail: str = "") -> None:
        msg = f"{name}: {detail}" if detail else name
        self.warnings.append(msg)
        print(f"  [WARN] {msg}")


def _load_logs(out_dir: Path) -> Tuple[List[Path], str, Optional[float]]:
    """Read Kaggle `.log` (JSON array or plain text) and fallback `.ipynb` stream outputs."""
    log_files = sorted(p for p in out_dir.glob("*.log") if p.is_file())
    chunks: List[str] = []
    max_time_s: Optional[float] = None

    for lp in log_files:
        raw = lp.read_text(encoding="utf-8", errors="replace")
        stripped = raw.lstrip()
        parsed_json = False
        if stripped.startswith("["):
            try:
                recs = json.loads(raw)
                if isinstance(recs, list) and all(isinstance(r, dict) for r in recs):
                    parsed_json = True
                    for r in recs:
                        d = r.get("data")
                        if isinstance(d, str):
                            chunks.append(d)
                        t = r.get("time")
                        if isinstance(t, (int, float)) and math.isfinite(float(t)):
                            ft = float(t)
                            if max_time_s is None or ft > max_time_s:
                                max_time_s = ft
            except Exception:
                parsed_json = False
        if not parsed_json:
            chunks.append(raw)

    if not log_files:
        nb_files = sorted(p for p in out_dir.glob("*.ipynb") if p.is_file())
        for nbp in nb_files:
            try:
                nb = json.loads(nbp.read_text(encoding="utf-8", errors="replace"))
                for cell in nb.get("cells", []):
                    for out in cell.get("outputs", []):
                        if out.get("output_type") == "stream":
                            txt = out.get("text", "")
                            chunks.append("".join(txt) if isinstance(txt, list) else str(txt))
                        elif out.get("output_type") == "error":
                            tb = out.get("traceback") or []
                            chunks.append("\n".join(str(x) for x in tb) + "\n")
                log_files.append(nbp)
            except Exception:
                pass

    return log_files, "".join(chunks), max_time_s


def _extract_audit_jsons(log_text: str, tag: str) -> List[Dict[str, Any]]:
    """Extract all JSON payloads printed on lines matching `[TAG] {...}`."""
    prefix = f"[{tag}]"
    results: List[Dict[str, Any]] = []
    for ln in log_text.splitlines():
        pos = ln.find(prefix)
        if pos < 0:
            continue
        rest = ln[pos + len(prefix):].strip()
        brace = rest.find("{")
        if brace < 0:
            continue
        payload = rest[brace:]
        try:
            obj = json.loads(payload)
            if isinstance(obj, dict):
                results.append(obj)
        except Exception:
            # Handle trailing characters after closing brace if any
            try:
                obj, _ = json.JSONDecoder().raw_decode(payload)
                if isinstance(obj, dict):
                    results.append(obj)
            except Exception:
                pass
    return results


def _find_notebook_for_frozen_check(out_dir: Path, arm: str, nb_path_arg: str) -> Optional[Path]:
    if nb_path_arg:
        p = Path(nb_path_arg)
        return p if p.is_file() else None
    for cand in sorted(out_dir.glob("*.ipynb")):
        if cand.is_file():
            return cand
    # Auto-locate matching built push notebook in scratch directory
    arm_lo = arm.lower()
    for pat in (f"tj_push_{arm_lo}_*/*.ipynb", f"jh_push_{arm_lo}_*/*.ipynb"):
        hits = sorted(SCRATCH_ROOT.glob(pat))
        if hits:
            return hits[0]
    return None


def _extract_cell7_frozen_sha(nb_path: Path) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Statically inspect Cell 7 for `FROZEN_SHA256` & verify `FROZEN_B64` sha256 without `exec()`."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells") or []
    if len(cells) <= 7:
        return None, None, f"Notebook has only {len(cells)} cells"
    c7_src = "".join(cells[7].get("source") or [])
    tree = ast.parse(c7_src)
    b85_lit = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "b85decode"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            b85_lit = node.args[0].value
            break
    if b85_lit is None:
        return None, None, "Could not locate b85decode literal in Cell 7"
    body = lzma.decompress(base64.b85decode(b85_lit)).decode("utf-8")
    body_tree = ast.parse(body)
    frozen_sha: Optional[str] = None
    frozen_b64: Optional[str] = None
    for node in body_tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
            if nm == "FROZEN_SHA256" and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                frozen_sha = node.value.value
            elif nm == "FROZEN_B64" and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                frozen_b64 = node.value.value
    b64_computed: Optional[str] = None
    if frozen_b64 is not None:
        raw_frozen = base64.b64decode(frozen_b64)
        b64_computed = hashlib.sha256(raw_frozen).hexdigest()
    return frozen_sha, b64_computed, None


def _scan_log_errors(log_text: str) -> List[str]:
    """Detect unhandled tracebacks, fatal errors, and audit fallback lines without false positives."""
    fatal_patterns = [
        re.compile(r"Traceback \(most recent call last\):"),
        re.compile(r"\b(?:AssertionError|RuntimeError|ModuleNotFoundError|ImportError|SyntaxError|NameError|KeyError|ValueError|TypeError|FileNotFoundError|CellExecutionError)\b:"),
        re.compile(r"CUDA out of memory", re.I),
        re.compile(r"\[AUDIT-[^\]]+\]\s+fallback\s+(?:unchanged|empty):", re.I),
        re.compile(r"\[AUDIT-[^\]]+\]\s+unexpected error:", re.I),
        re.compile(r"\[apex-extlib\]\s+overlay failed", re.I),
        re.compile(r"SHA mismatch for ", re.I),
        re.compile(r"hash mismatch!", re.I),
    ]
    hits: List[str] = []
    for ln_no, ln in enumerate(log_text.splitlines(), 1):
        for pat in fatal_patterns:
            if pat.search(ln):
                hits.append(f"L{ln_no}: {ln.strip()[:180]}")
                break
    return hits


def verify_submission_and_proof(
    cc: CheckCollector,
    out_dir: Path,
    expected_rows: int,
    log_text: str,
) -> Dict[str, Any]:
    sub_p = out_dir / "submission.csv"
    proof_p = out_dir / "000-v66ag-proof.json"
    summary: Dict[str, Any] = {}

    if not cc.check(sub_p.is_file(), "submission.csv exists", str(sub_p)):
        return summary

    sub_bytes = sub_p.read_bytes()
    sub_sha = hashlib.sha256(sub_bytes).hexdigest()
    summary["submission_sha256"] = sub_sha

    df = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    cols = list(df.columns)
    cc.check(cols == ["molecule_id", "smiles"], "submission.csv exact columns", f"cols={cols}")
    cc.check(len(df) == expected_rows, "submission.csv exact row count", f"rows={len(df)} (expected {expected_rows})")

    mids = [str(m).strip() for m in df["molecule_id"]]
    n_empty_mid = sum(1 for m in mids if not m or m.lower() == "nan")
    n_dup_mid = len(mids) - len(set(mids))
    cc.check(
        n_empty_mid == 0 and n_dup_mid == 0,
        "submission.csv unique non-empty molecule_id",
        f"empty={n_empty_mid}, dup={n_dup_mid}",
    )

    n_empty_tok = 0
    n_nan_tok = 0
    n_salt = 0
    n_rdkit_invalid = 0
    n_dup_ik14_rows = 0
    n_bad_len_rows = 0
    min_cands = 10**9
    max_cands = 0
    n_full25 = 0
    bad_examples: List[str] = []

    for mid, raw in zip(mids, df["smiles"]):
        raw_s = str(raw)
        if not raw_s.strip() or raw_s.strip().lower() in ("nan", "none"):
            n_empty_tok += 1
            n_bad_len_rows += 1
            if len(bad_examples) < 5:
                bad_examples.append(f"{mid}:empty_row")
            continue
        parts = raw_s.split(";")
        if any(not p.strip() for p in parts):
            n_empty_tok += 1
            if len(bad_examples) < 5:
                bad_examples.append(f"{mid}:empty_semicolon_slot")
        toks = [p.strip() for p in parts if p.strip()]
        n_c = len(toks)
        min_cands = min(min_cands, n_c)
        max_cands = max(max_cands, n_c)
        if n_c == 25:
            n_full25 += 1
        if n_c < 1 or n_c > 25:
            n_bad_len_rows += 1
            if len(bad_examples) < 5:
                bad_examples.append(f"{mid}:n_cands={n_c}")

        iks: List[str] = []
        for s in toks:
            if s.lower() in ("nan", "none", "null"):
                n_nan_tok += 1
                if len(bad_examples) < 5:
                    bad_examples.append(f"{mid}:nan_token={s}")
                continue
            if "." in s:
                n_salt += 1
                if len(bad_examples) < 5:
                    bad_examples.append(f"{mid}:salt={s[:40]}")
            mol = Chem.MolFromSmiles(s)
            if mol is None or mol.GetNumAtoms() == 0:
                n_rdkit_invalid += 1
                if len(bad_examples) < 5:
                    bad_examples.append(f"{mid}:invalid={s[:40]}")
            else:
                ik14 = MolToInchiKey(mol)[:14]
                iks.append(ik14)
        if len(iks) != len(set(iks)):
            n_dup_ik14_rows += 1
            if len(bad_examples) < 5:
                bad_examples.append(f"{mid}:dup_ik14")

    summary.update(
        rows=len(df),
        min_cands=min_cands if min_cands < 10**9 else 0,
        max_cands=max_cands,
        full25_rows=n_full25,
        empty_tok=n_empty_tok,
        nan_tok=n_nan_tok,
        salts=n_salt,
        rdkit_invalid=n_rdkit_invalid,
        dup_ik14_rows=n_dup_ik14_rows,
        bad_len_rows=n_bad_len_rows,
    )
    cc.check(
        n_bad_len_rows == 0,
        "submission.csv 1..25 candidates per row",
        f"min={summary['min_cands']}, max={max_cands}, full25={n_full25}, bad_rows={n_bad_len_rows}",
    )
    cc.check(
        n_empty_tok == 0 and n_nan_tok == 0 and n_salt == 0 and n_rdkit_invalid == 0,
        "submission.csv 0 NaN/empty/salt/RDKit-invalid SMILES",
        f"empty={n_empty_tok}, nan={n_nan_tok}, salts={n_salt}, rdkit_invalid={n_rdkit_invalid}"
        + (f", examples={bad_examples}" if bad_examples else ""),
    )
    cc.check(
        n_dup_ik14_rows == 0,
        "submission.csv 0 duplicate ik14 per row",
        f"dup_ik14_rows={n_dup_ik14_rows}",
    )

    if cc.check(proof_p.is_file(), "000-v66ag-proof.json exists", str(proof_p)):
        pf = json.loads(proof_p.read_text(encoding="utf-8"))
        summary["proof"] = pf
        cc.check(
            pf.get("tag") == EXPECTED_PROOF_TAG,
            "000-v66ag-proof.json exact tag",
            f"tag={pf.get('tag')!r}",
        )
        cc.check(
            int(pf.get("rows", -1)) == expected_rows and int(pf.get("analog_rows", 0)) > 0,
            "000-v66ag-proof.json row counts",
            f"rows={pf.get('rows')}, analog_rows={pf.get('analog_rows')}",
        )
        cc.check(
            pf.get("sha256") == sub_sha,
            "000-v66ag-proof.json SHA-256 matches submission.csv",
            f"proof={str(pf.get('sha256', ''))[:16]}... vs sub={sub_sha[:16]}...",
        )
        if log_text:
            cc.check(
                sub_sha in log_text,
                "Log proof output matches final submission.csv SHA-256",
                f"sha={sub_sha[:16]}...",
            )

    return summary


def verify_logs(
    cc: CheckCollector,
    out_dir: Path,
    arm: str,
    allow_r1: bool,
    use_v12_fusion: bool,
    use_stage_d: bool,
    expected_backbones: int,
    max_runtime_min: float,
    nb_path_arg: str,
    require_denovo: bool,
) -> Dict[str, Any]:
    log_files, log_text, max_time_s = _load_logs(out_dir)
    summary: Dict[str, Any] = {"log_files": [str(p) for p in log_files]}

    if not cc.check(bool(log_files) and len(log_text) > 0, "Log file(s) found and non-empty", f"files={[p.name for p in log_files]}"):
        return summary

    # 1. Zero tracebacks / errors / fallback strings
    err_hits = _scan_log_errors(log_text)
    summary["error_hits"] = err_hits[:10]
    cc.check(
        len(err_hits) == 0,
        "Log contains ZERO tracebacks/errors/fallback strings",
        f"hits={len(err_hits)}" + (f" | first={err_hits[0]}" if err_hits else ""),
    )

    # 2. Runtime < max_runtime_min (60 min)
    if max_time_s is not None:
        runtime_min = max_time_s / 60.0
        summary["runtime_s"] = round(max_time_s, 2)
        summary["runtime_min"] = round(runtime_min, 2)
        cc.check(
            runtime_min < max_runtime_min,
            f"Kernel runtime < {max_runtime_min:.0f} min",
            f"{runtime_min:.2f} min ({max_time_s:.1f}s)",
        )
    else:
        cc.warn("Kernel runtime check", "No numeric timestamps in log (non-JSON plain text log)")

    # 3. Cell 18 119-row NIST compliance filter
    m_nist = re.search(
        r"\[apex-extlib\]\s+compliance\s+\(rule\s+750330\):\s+excluded_rows=(\d+)\s+matched_rows_from_excluded=(\d+)",
        log_text,
    )
    if cc.check(m_nist is not None, "Cell 18 NIST compliance line present", m_nist.group(0) if m_nist else "missing"):
        excl_rows = int(m_nist.group(1))
        matched_excl = int(m_nist.group(2))
        summary["nist_excluded_rows"] = excl_rows
        summary["nist_matched_from_excluded"] = matched_excl
        cc.check(
            excl_rows == EXPECTED_NIST_EXCLUDED_ROWS and matched_excl == 0,
            "Cell 18 NIST filter exact counts (excluded=119, matched=0)",
            f"excluded_rows={excl_rows}, matched_rows_from_excluded={matched_excl}",
        )

    # 4. FROZEN_SHA256 verification (log execution marker + static Cell 7 check when notebook available)
    cc.check(
        "8 modules and the pinned pipeline source ready" in log_text,
        "Cell 7 pinned pipeline module verification passed in log",
    )
    m_log_fsha = re.search(r"FROZEN_SHA256\s*[=:]\s*['\"]?([0-9a-f]{16,64})", log_text)
    if m_log_fsha:
        cc.check(
            EXPECTED_FROZEN_SHA256.startswith(m_log_fsha.group(1)) or m_log_fsha.group(1) == EXPECTED_FROZEN_SHA256,
            "Log FROZEN_SHA256 matches expected",
            m_log_fsha.group(1),
        )
    nb_p = _find_notebook_for_frozen_check(out_dir, arm, nb_path_arg)
    if nb_p is not None:
        fsha, b64_sha, err = _extract_cell7_frozen_sha(nb_p)
        summary["frozen_sha256_checked_from"] = str(nb_p)
        summary["frozen_sha256"] = fsha
        cc.check(
            err is None and fsha == EXPECTED_FROZEN_SHA256 and b64_sha == EXPECTED_FROZEN_SHA256,
            "Cell 7 FROZEN_SHA256 == d1e757c2b71b46e6... (and FROZEN_B64 verified)",
            f"nb={nb_p.name}, sha={str(fsha)[:16]}..., b64_match={b64_sha == EXPECTED_FROZEN_SHA256}"
            + (f", err={err}" if err else ""),
        )
    else:
        cc.warn(
            "Cell 7 static FROZEN_SHA256 check",
            "No .ipynb in out_dir or matching scratch push dir (pass --nb_path to verify statically)",
        )

    # 5. Cell 41 B8-GARL NEG TF audit
    b8_auds = _extract_audit_jsons(log_text, "AUDIT-V148A-B8GARL-NEG-TF")
    if cc.check(len(b8_auds) >= 1, "Cell 41 [AUDIT-V148A-B8GARL-NEG-TF] present", f"count={len(b8_auds)}"):
        b8 = b8_auds[-1]
        summary["b8_garl_neg"] = b8
        fmax = float(b8.get("fourier_max", 0.0) or 0.0)
        cc.check(
            int(b8.get("scored", 0)) >= 1 and abs(fmax - 62831.8594) < 0.1,
            "Cell 41 B8-GARL NEG TF scored>=1 & exact FP32 Fourier 62831.8594",
            f"scored={b8.get('scored')}, fourier_max={fmax}, skipped_long={b8.get('skipped_long_cands')}",
        )

    # 6. V12+RRKM 8-model fusion audit (when use_v12_fusion=1)
    v12_tag = f"AUDIT-{arm}-V12RRKM8"
    v12_auds = _extract_audit_jsons(log_text, v12_tag)
    if use_v12_fusion:
        if cc.check(len(v12_auds) >= 1, f"[{v12_tag}] present (use_v12_fusion=1)", f"count={len(v12_auds)}"):
            v12 = v12_auds[-1]
            summary["v12_rrkm8"] = v12
            cc.check(
                v12.get("status") == "ok"
                and int(v12.get("n_models", 0)) == 8
                and int(v12.get("n_mols_scored", 0)) >= 1
                and v12.get("adduct_check") == EXPECTED_ADDUCT_CHECK,
                f"[{v12_tag}] status=ok, n_models=8, scored>=1, 1-indexed adduct_check",
                f"status={v12.get('status')}, n_models={v12.get('n_models')}, scored={v12.get('n_mols_scored')}, adduct={v12.get('adduct_check')}",
            )
    else:
        cc.check(
            len(v12_auds) == 0,
            f"[{v12_tag}] absent when use_v12_fusion=0",
            f"count={len(v12_auds)}",
        )

    # 7. Meta-fusion audit ([AUDIT-<ARM>-CONTS1-META])
    meta_tag = f"AUDIT-{arm}-CONTS1-META"
    meta_auds = _extract_audit_jsons(log_text, meta_tag)
    if cc.check(len(meta_auds) >= 1, f"[{meta_tag}] present", f"count={len(meta_auds)}"):
        ma = meta_auds[-1]
        summary["meta_fusion"] = {k: ma.get(k) for k in ("v12_mode", "total_changed", "total_r1_changed", "enable_extreme_shield_unlock", "seconds")}
        st = ma.get("stats") or {}
        exp_v12_mode = "neg_and_blind" if use_v12_fusion else "none"
        cc.check(
            ma.get("v12_mode") == exp_v12_mode
            and int(st.get("e1_cont_mols", 0)) >= 1
            and int(st.get("a_r225_changed", 0)) >= 1,
            f"[{meta_tag}] v12_mode={exp_v12_mode}, e1_cont_mols>=1, a_r225_changed>=1",
            f"v12_mode={ma.get('v12_mode')}, e1_cont_mols={st.get('e1_cont_mols')}, a_r225_changed={st.get('a_r225_changed')}",
        )

    # 8. Stage-D Outsider Rescue audit (when use_stage_d=1)
    sd_tag_inner = f"AUDIT-{arm}-OUTSIDER-TIERED"
    sd_tag_outer = f"AUDIT-{arm}-STAGED"
    sd_inner = _extract_audit_jsons(log_text, sd_tag_inner)
    sd_outer = _extract_audit_jsons(log_text, sd_tag_outer)
    if use_stage_d:
        sd_auds = sd_outer if sd_outer else sd_inner
        if cc.check(len(sd_auds) >= 1, f"Stage-D [{sd_tag_inner}]/[{sd_tag_outer}] present (use_stage_d=1)", f"inner={len(sd_inner)}, outer={len(sd_outer)}"):
            sd = sd_auds[-1]
            summary["stage_d"] = {k: sd.get(k) for k in ("status", "scored_mols", "outsiders_scored", "v12_rrkm_used", "v12_n_models", "qual_r1", "qual_r2", "qual_r3", "propagated_scores", "seconds")}
            cc.check(
                sd.get("status") in ("dryrun_smoke_ok", "applied")
                and int(sd.get("scored_mols", 0)) >= 1
                and bool(sd.get("v12_rrkm_used"))
                and int(sd.get("v12_n_models", 0)) == 8
                and int((sd.get("src_counts") or {}).get("analog_cands", 0)) >= 1,
                "Stage-D status/scored_mols/v12_rrkm_8/analog_cands invariants",
                f"status={sd.get('status')}, scored={sd.get('scored_mols')}, v12_used={sd.get('v12_rrkm_used')}, v12_n={sd.get('v12_n_models')}, analog_cands={(sd.get('src_counts') or {}).get('analog_cands')}",
            )
            if arm.upper().startswith("V153"):
                cc.check(
                    len(sd_outer) >= 1 and "propagated_scores" in sd_outer[-1],
                    f"Stage-D [{sd_tag_outer}] v153 score-propagation wrapper line present",
                    f"propagated_scores={sd_outer[-1].get('propagated_scores') if sd_outer else 'missing'}",
                )
    else:
        cc.check(
            len(sd_inner) == 0 and len(sd_outer) == 0,
            "Stage-D audit lines absent when use_stage_d=0",
            f"inner={len(sd_inner)}, outer={len(sd_outer)}",
        )

    # 9. De Novo v153 Court audit ([AUDIT-<ARM>-DENOVO153])
    dn_tag = f"AUDIT-{arm}-DENOVO153"
    dn_auds = _extract_audit_jsons(log_text, dn_tag)
    if require_denovo:
        if cc.check(len(dn_auds) >= 1, f"[{dn_tag}] present", f"count={len(dn_auds)}"):
            dn = dn_auds[-1]
            summary["denovo153"] = dn
            cc.check(
                dn.get("status") in ("dryrun_smoke_ok", "applied", "applied_zero_passed", "applied_zero_novel"),
                f"[{dn_tag}] valid status",
                f"status={dn.get('status')!r}",
            )
            cc.check(
                dn.get("continuum_gate_model") == EXPECTED_GATE_MODEL,
                f"[{dn_tag}] continuum_gate_model == {EXPECTED_GATE_MODEL}",
                f"got={dn.get('continuum_gate_model')!r}",
            )
            cc.check(
                dn.get("site_dir_ok") is True,
                f"[{dn_tag}] site_dir_ok == True",
                f"got={dn.get('site_dir_ok')!r}",
            )
            bbs = dn.get("backbones_used") or []
            cc.check(
                len(bbs) >= expected_backbones,
                f"[{dn_tag}] len(backbones_used) >= {expected_backbones}",
                f"loaded={len(bbs)} ({bbs})",
            )
            cc.check(
                int(dn.get("selected_mols", 0)) >= 1,
                f"[{dn_tag}] selected_mols >= 1",
                f"selected_mols={dn.get('selected_mols')}",
            )
            k1 = dn.get("side1_median_dr_fw_k1")
            k3 = dn.get("side1_median_dr_fw_k3")
            cc.check(
                k1 is not None and k3 is not None and math.isfinite(float(k1)) and math.isfinite(float(k3)),
                f"[{dn_tag}] side1_median_dr_fw_k1 & k3 non-null finite",
                f"k1={k1}, k3={k3}",
            )
            pf_sum = dn.get("p_fail_summary") or {}
            cc.check(
                int(pf_sum.get("n_elig", 0)) >= 1,
                f"[{dn_tag}] p_fail_summary.n_elig >= 1",
                f"p_fail_summary={pf_sum}",
            )
            sl_pos = int(dn.get("shortlisted_pos", 0))
            sl_neg = int(dn.get("shortlisted_neg", 0))
            if sl_pos >= 1:
                cc.check(
                    int(dn.get("gl_scored", 0)) >= 1 and int(dn.get("ice_scored", 0)) >= 1,
                    f"[{dn_tag}] POS Supreme Court GL & ICE executed (shortlisted_pos={sl_pos})",
                    f"gl_scored={dn.get('gl_scored')}, ice_scored={dn.get('ice_scored')}",
                )
            else:
                cc.warn(f"[{dn_tag}] POS GL/ICE check", "shortlisted_pos == 0")

            if (sl_pos + sl_neg) >= 1:
                cc.check(
                    not dn.get("v12_judge_err")
                    and int(dn.get("v12_judge_scored", 0)) >= 1
                    and int(dn.get("v12_judge_n_models", 0)) == 8,
                    f"[{dn_tag}] Stage-3C V12+RRKM 8-model judge clean (shortlisted={sl_pos + sl_neg})",
                    f"v12_judge_n_models={dn.get('v12_judge_n_models')}, v12_judge_scored={dn.get('v12_judge_scored')}, v12_judge_err={dn.get('v12_judge_err')!r}",
                )
            else:
                cc.warn(f"[{dn_tag}] Stage-3C V12+RRKM check", "shortlisted_pos + shortlisted_neg == 0")

            cc.check(
                bool(dn.get("allow_r1")) is allow_r1,
                f"[{dn_tag}] allow_r1 matches expected ({allow_r1})",
                f"got={dn.get('allow_r1')!r}",
            )
            if not allow_r1:
                cc.check(
                    int(dn.get("r1_changed", -1)) == 0 and int(dn.get("applied_r1", -1)) == 0,
                    f"[{dn_tag}] R1-LOCK invariant (r1_changed == 0 & applied_r1 == 0 when allow_r1=0)",
                    f"r1_changed={dn.get('r1_changed')}, applied_r1={dn.get('applied_r1')}",
                )

    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-Only Phase-B Kaggle Output Verifier for CASMI26 v153a–e")
    ap.add_argument("--arm", required=True, help="Arm tag prefix, e.g. V153A, V153B, V153C, V153D, V153E")
    ap.add_argument("--out_dir", required=True, help="Directory containing fetched Kaggle kernel outputs")
    ap.add_argument("--allow_r1", type=int, choices=(0, 1), required=True, help="0 if R1-locked, 1 if @R1 unlock enabled")
    ap.add_argument("--use_v12_fusion", type=int, choices=(0, 1), required=True, help="0 if v152a zero-V12 fusion, 1 if 8-avg V12+RRKM fusion")
    ap.add_argument("--use_stage_d", type=int, choices=(0, 1), required=True, help="0 if Stage-D disabled, 1 if enabled")
    ap.add_argument("--expected_backbones", type=int, default=5, help="Minimum expected De Novo backbones loaded (default: 5)")
    ap.add_argument("--nb_path", default="", help="Optional .ipynb path to statically verify Cell 7 FROZEN_SHA256")
    ap.add_argument("--expected_rows", type=int, default=400, help="Expected submission.csv row count (default: 400)")
    ap.add_argument("--max_runtime_min", type=float, default=60.0, help="Maximum allowed commit runtime in minutes (default: 60.0)")
    ap.add_argument("--require_denovo", type=int, choices=(0, 1), default=1, help="1 to require [AUDIT-<ARM>-DENOVO153] (default: 1)")
    args = ap.parse_args()

    arm = args.arm.strip().upper()
    out_dir = Path(args.out_dir).expanduser().resolve()
    print(f"==================== PHASE-B KAGGLE OUTPUT VERIFIER: {arm} ====================")
    print(
        f"out_dir={out_dir} | allow_r1={args.allow_r1} | use_v12_fusion={args.use_v12_fusion} | "
        f"use_stage_d={args.use_stage_d} | expected_backbones={args.expected_backbones}"
    )

    cc = CheckCollector()
    if not cc.check(out_dir.is_dir(), "out_dir exists", str(out_dir)):
        print(f"\n>>> VERDICT [{arm}]: FAIL (0 passed, {len(cc.failed)} failed) <<<")
        return 1

    log_files, log_text, _ = _load_logs(out_dir)
    verify_logs(
        cc=cc,
        out_dir=out_dir,
        arm=arm,
        allow_r1=bool(args.allow_r1),
        use_v12_fusion=bool(args.use_v12_fusion),
        use_stage_d=bool(args.use_stage_d),
        expected_backbones=int(args.expected_backbones),
        max_runtime_min=float(args.max_runtime_min),
        nb_path_arg=str(args.nb_path),
        require_denovo=bool(args.require_denovo),
    )
    verify_submission_and_proof(
        cc=cc,
        out_dir=out_dir,
        expected_rows=int(args.expected_rows),
        log_text=log_text,
    )

    verdict = "PASS" if len(cc.failed) == 0 else "FAIL"
    print(
        f"\n>>> VERDICT [{arm}]: {verdict} "
        f"(passed={len(cc.passed)}, failed={len(cc.failed)}, warnings={len(cc.warnings)}) <<<"
    )
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
