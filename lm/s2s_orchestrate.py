#!/usr/bin/env python3
"""Mac-side orchestrator for downstream Spec2Smiles Colab training & evaluation.

  caffeinate -i python3 lm/s2s_orchestrate.py --plan lm/plan_s2s_v1.json

Every --interval seconds:
  * If the Colab session is gone -> create one (H100, else A100), install packages, push code + Kaggle token,
    pull smiles_lm.pt from the Kaggle kernel (or upload local fallback if needed), prepare the competition
    spectral arrays (~2-3 min), and launch s2s_train.py;
  * Mirror runner.log, progress.json, metrics.json, submission.csv, and spec2smiles_model.pt back to
    results/<plan_name>/<run_name>/ on the Mac;
  * Also pushes spec2smiles_model.pt directly from Colab to the private Kaggle Dataset
    (johnnyhyland/casmi-2026-spec2smiles-model) via the Kaggle CLI.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLABX = str(HERE / "colabx")
SESSION = "casmi"
R_RES = "/content/results"
R_DATA = "/content/ws/s2s_data"
R_LM = "/content/ws/lm_ckpt/smiles_lm.pt"
CHUNK = "24M"
LOG = None


def log(*a):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def cx(args, timeout=900, retries=3, input_text=None):
    out = ""
    for i in range(retries):
        try:
            p = subprocess.run([COLABX] + args, capture_output=True, text=True, timeout=timeout, input=input_text)
            out = p.stdout + p.stderr
            transient = (
                "Connection was lost" in out or "Service Unavailable" in out
                or "502" in out or "503" in out or "Internal Server Error" in out
            )
            if p.returncode == 0 and not transient:
                return 0, out
            if not transient:
                return p.returncode, out
        except subprocess.TimeoutExpired:
            out = f"timeout after {timeout}s"
        log(f"  colab {' '.join(args[:2])} attempt {i + 1} failed: {out.strip()[-300:]}")
        time.sleep(20 * (i + 1))
    return 1, out


def rexec(code, timeout=900):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        rc, out = cx(["exec", "-s", SESSION, "-f", path], timeout=timeout)
    finally:
        os.unlink(path)
    return out if rc == 0 else None


def session_alive():
    rc, out = cx(["status", "-s", SESSION], timeout=180, retries=2)
    return rc == 0 and "Status:" in out


def create_session():
    for gpu in ("H100", "A100"):
        log(f"creating session with {gpu} ...")
        rc, out = cx(["new", "--gpu", gpu, "-s", SESSION], timeout=600, retries=1)
        if rc == 0 and "READY" in out:
            log(f"session ready ({gpu})")
            return gpu
        log(f"  {gpu} unavailable: {out.strip()[-200:]}")
    return None


STATUS_CODE = r"""
import os, json
R = "%(res)s"
def alive(pidfile, needle):
    try:
        pid = int(open(pidfile).read()); os.kill(pid, 0)
        return needle in open(f"/proc/{pid}/cmdline").read()
    except Exception:
        return False
st = {
    "runner_alive": alive(R + "/s2s_runner.pid", "s2s_train.py"),
    "data_ready": os.path.exists("%(data)s/PREP_DONE"),
    "prep_alive": alive("/content/ws/s2s_prep.pid", "s2s_prep.py"),
    "lm_size": os.path.getsize("%(lm)s") if os.path.exists("%(lm)s") else 0,
    "all_done": os.path.exists(R + "/ALL_DONE"),
    "runs": {},
}
if os.path.isdir(R):
    for n in sorted(os.listdir(R)):
        d = os.path.join(R, n)
        if os.path.isdir(d):
            st["runs"][n] = {
                f: [os.path.getsize(os.path.join(d, f)), os.path.getmtime(os.path.join(d, f))]
                for f in os.listdir(d)
            }
print("STATUS_JSON:" + json.dumps(st))
"""


def remote_status(r_res: str):
    out = rexec(STATUS_CODE % {"res": r_res, "data": R_DATA, "lm": R_LM}, timeout=300)
    if not out:
        return None
    for line in out.splitlines():
        if line.startswith("STATUS_JSON:"):
            return json.loads(line[len("STATUS_JSON:"):])
    return None


def push_code():
    extra = []
    for kfile in ("access_token", "kaggle.json"):
        kp = Path(f"~/.kaggle/{kfile}").expanduser()
        if kp.exists():
            extra.append(f"{kp}=/root/.kaggle/{kfile}")
    p = subprocess.run([sys.executable, str(HERE / "make_push.py")] + extra, capture_output=True, text=True, check=True)
    out = rexec(p.stdout, timeout=300)
    log("pushed code:", (out or "FAILED").strip()[-80:])
    return out is not None


def upload_file(local, remote):
    local = Path(local)
    tmpd = Path(tempfile.mkdtemp())
    try:
        subprocess.run(["split", "-b", CHUNK, str(local), str(tmpd / "part_")], check=True)
        parts = sorted(tmpd.iterdir())
        rdir = f"/content/xfer_up/{local.name}"
        rexec(f"import os, shutil\nshutil.rmtree({rdir!r}, ignore_errors=True)\nos.makedirs({rdir!r})\nprint('ok')")
        for p in parts:
            rc, out = cx(["upload", "-s", SESSION, str(p), f"{rdir}/{p.name}"], timeout=900)
            if rc != 0:
                log(f"  upload failed {p}: {out[-200:]}")
                return False
        out = rexec(
            f"import os, glob\nos.makedirs(os.path.dirname({remote!r}), exist_ok=True)\n"
            f"tmp = {remote!r} + '.part'\n"
            f"with open(tmp, 'wb') as w:\n"
            f"    for p in sorted(glob.glob({rdir!r} + '/part_*')):\n"
            f"        w.write(open(p, 'rb').read())\n"
            f"assert os.path.getsize(tmp) == {local.stat().st_size}\n"
            f"os.replace(tmp, {remote!r})\nprint('assembled')"
        )
        return out is not None and "assembled" in out
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


def download_small(remote, local):
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(local.suffix + ".dl")
    rc, out = cx(["download", "-s", SESSION, remote, str(tmp)], timeout=600, retries=2)
    if rc == 0 and tmp.exists():
        os.replace(tmp, local)
        return True
    return False


def download_large(remote, local, size):
    rdir = "/content/xfer_down"
    out = rexec(
        f"import os, shutil, subprocess\nshutil.rmtree({rdir!r}, ignore_errors=True)\nos.makedirs({rdir!r})\n"
        f"shutil.copy({remote!r}, {rdir!r} + '/snap')\n"
        f"print('SIZE', os.path.getsize({rdir!r} + '/snap'))\n"
        f"subprocess.run(['split', '-b', '{CHUNK}', {rdir!r} + '/snap', {rdir!r} + '/part_'], check=True)\n"
        f"os.remove({rdir!r} + '/snap')\nprint('PARTS', ' '.join(sorted(p for p in os.listdir({rdir!r}))))",
        timeout=600,
    )
    if not out or "PARTS" not in out:
        return False
    snap_size = int(next(l for l in out.splitlines() if l.startswith("SIZE")).split()[1])
    parts = next(l for l in out.splitlines() if l.startswith("PARTS")).split()[1:]
    tmpd = Path(tempfile.mkdtemp())
    try:
        for p in parts:
            rc, o = cx(["download", "-s", SESSION, f"{rdir}/{p}", str(tmpd / p)], timeout=900)
            if rc != 0:
                log(f"  chunk download failed {p}: {o[-200:]}")
                return False
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_suffix(".part")
        with open(tmp, "wb") as w:
            for p in parts:
                w.write((tmpd / p).read_bytes())
        if tmp.stat().st_size != snap_size:
            return False
        os.replace(tmp, local)
        log(f"  downloaded {local.name} ({snap_size / 1e6:.1f} MB)")
        return True
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


def setup_session(plan):
    rc, out = cx(["install", "-s", SESSION, "rdkit", "kaggle", "numba", "scipy", "scikit-learn"], timeout=900)
    log("install:", "ok" if rc == 0 else out[-300:])
    push_code()
    kernel_lm = plan.get("kernel_lm", "johnnyhyland/casmi-2026-smiles-lm")
    log(f"launching s2s_prep.py on VM (kernel={kernel_lm}) ...")
    rexec(
        "import subprocess, os\nos.makedirs('/content/ws', exist_ok=True)\n"
        f"p = subprocess.Popen(['python', '-u', 's2s_prep.py', '--root', '/content/ws', '--kernel', {kernel_lm!r}], "
        "cwd='/content/lm', stdout=open('/content/ws/s2s_prep.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)\n"
        "open('/content/ws/s2s_prep.pid', 'w').write(str(p.pid))\nprint('ok')"
    )


def ensure_lm_ready(plan, st):
    """Ensure /content/ws/lm_ckpt/smiles_lm.pt is present and valid; upload fallback from Mac if needed."""
    local_cache = HERE.parent / "results" / "kaggle_smiles_lm" / "smiles_lm.pt"
    if st.get("lm_size", 0) > 1_000_000:
        if not local_cache.exists():
            log("caching Kaggle kernel smiles_lm.pt locally on Mac ...")
            download_large(R_LM, local_cache, st["lm_size"])
        return True
    fallback = HERE.parent / plan.get("fallback_lm", "results/plan_v5/s50_aug80_do10/best.pt")
    if local_cache.exists() and local_cache.stat().st_size > 1_000_000:
        src = local_cache
    elif fallback.exists():
        src = fallback
    else:
        log(f"ERROR: neither remote {R_LM} nor local fallback {fallback} exists!")
        return False
    log(f"uploading local LM checkpoint {src} ({src.stat().st_size / 1e6:.1f} MB) -> {R_LM} ...")
    return upload_file(src, R_LM)


def start_runner(plan_name: str, r_res: str):
    push_code()
    out = rexec(
        f"import subprocess, os, signal\n"
        f"subprocess.run(['pkill', '-9', '-f', 's2s_train.py'], check=False)\n"
        f"os.makedirs({r_res!r}, exist_ok=True)\n"
        f"try: os.remove({r_res!r} + '/ALL_DONE')\nexcept FileNotFoundError: pass\n"
        f"p = subprocess.Popen(['python', '-u', 's2s_train.py', '--plan', '/content/lm/{plan_name}', "
        f"'--data', {R_DATA!r}, '--lm', {R_LM!r}, '--out', {r_res!r}], cwd='/content/lm', "
        f"stdout=open({r_res!r} + '/runner.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
        f"open({r_res!r} + '/s2s_runner.pid', 'w').write(str(p.pid))\nprint('STARTED', p.pid)"
    )
    log("runner:", (out or "FAILED").strip())


def sync_results(local_root: Path, r_res: str, st: dict, dl_ckpt_map: dict):
    download_small(f"{r_res}/runner.log", local_root / "runner.log")
    for name, files in st.get("runs", {}).items():
        ld = local_root / name
        for fn in ("progress.json", "metrics.json", "submission.csv", "DONE"):
            if fn in files and (fn != "DONE" or not (ld / "DONE").exists()):
                download_small(f"{r_res}/{name}/{fn}", ld / fn)
        if dl_ckpt_map.get(name, True) and "spec2smiles_model.pt" in files and (ld / "DONE").exists():
            rsize = files["spec2smiles_model.pt"][0]
            lp = ld / "spec2smiles_model.pt"
            if not lp.exists() or lp.stat().st_size != rsize:
                download_large(f"{r_res}/{name}/spec2smiles_model.pt", lp, rsize)


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--interval", type=int, default=45)
    ap.add_argument("--keep-session", action="store_true", help="Do not stop Colab session after completion")
    a = ap.parse_args()

    plan_path = Path(a.plan).resolve()
    plan = json.load(open(plan_path))
    run_names = [r["name"] for r in plan["runs"]]
    dl_ckpt_map = {r["name"]: bool(r.get("download_ckpt", False)) for r in plan["runs"]}
    r_res = f"{R_RES}/{plan['name']}"
    local_root = HERE.parent / "results" / plan["name"]
    local_root.mkdir(parents=True, exist_ok=True)
    LOG = local_root / "orchestrate.log"
    log(f"=== s2s orchestrating {plan['name']}: {run_names} -> {local_root} ===")

    def all_synced():
        for n in run_names:
            if not (local_root / n / "DONE").exists():
                return False
            if dl_ckpt_map.get(n, True) and not (local_root / n / "spec2smiles_model.pt").exists():
                return False
        return True

    while True:
        try:
            if all_synced():
                if a.keep_session:
                    log("all runs finished and synced locally (--keep-session set; leaving Colab VM warm)")
                else:
                    log("all runs finished and downloaded locally; stopping Colab session")
                    cx(["stop", "-s", SESSION], timeout=120, retries=1)
                break

            if not session_alive():
                log("no active session -> creating")
                if not create_session():
                    time.sleep(a.interval)
                    continue
                setup_session(plan)

            st = remote_status(r_res)
            if st is None:
                log("could not query remote status")
                time.sleep(a.interval)
                continue

            if not st["data_ready"]:
                if not st["prep_alive"]:
                    log("s2s_prep not running and data not ready -> restarting prep")
                    setup_session(plan)
                else:
                    download_small("/content/ws/s2s_prep.log", local_root / "s2s_prep.log")
                    tail = (local_root / "s2s_prep.log").read_text().splitlines()[-1:] if (local_root / "s2s_prep.log").exists() else []
                    log(f"waiting for s2s_prep ... {tail}")
                time.sleep(a.interval)
                continue

            if not ensure_lm_ready(plan, st):
                time.sleep(a.interval)
                continue

            sync_results(local_root, r_res, st, dl_ckpt_map)
            plan_runs_done = st["all_done"] and all(
                n in st.get("runs", {}) and "DONE" in st["runs"][n] for n in run_names
            )
            if plan_runs_done:
                sync_results(local_root, r_res, st, dl_ckpt_map)
                continue

            active_matches_plan = st["runner_alive"] and any(n in st.get("runs", {}) for n in run_names)
            if not active_matches_plan:
                if (local_root / "runner.log").exists() and "Traceback" in (local_root / "runner.log").read_text() and any(n in st.get("runs", {}) for n in run_names):
                    log("ERROR: s2s_train.py crashed with Traceback! Check runner.log.")
                    break
                log("runner not alive (or running superseded run) -> starting s2s_train.py")
                if (local_root / "runner.log").exists():
                    (local_root / "runner.log").unlink()
                start_runner(plan_path.name, r_res)
            else:
                tail = (local_root / "runner.log").read_text().splitlines()[-2:] if (local_root / "runner.log").exists() else []
                log(f"running | tail: {' // '.join(tail)}")
        except KeyboardInterrupt:
            log("interrupted by user")
            break
        except Exception as e:
            log(f"loop error: {e!r}")
        time.sleep(a.interval)


if __name__ == "__main__":
    main()

