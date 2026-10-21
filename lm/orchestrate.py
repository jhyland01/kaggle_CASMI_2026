#!/usr/bin/env python3
"""Mac-side orchestrator: keeps a run plan going on Colab and mirrors results locally (the Mac is the source of truth).

  caffeinate -i python3 lm/orchestrate.py --plan lm/plan_v4.json

Every --interval seconds:
  * if the Colab session is gone -> create one (H100, else A100), install packages, push code + Kaggle token,
    rebuild the corpus from Kaggle (~9 min), upload local results (finished runs + latest checkpoint of the
    unfinished run) and start the runner -> resumes where it left off;
  * if the runner is not alive and the plan is unfinished -> restart it;
  * download runner.log / progress.json / metrics.json, and model.pt (finished runs, and the active run every
    --ckpt_every minutes) into results/<plan name>/.
Stops the session and exits when the plan is finished and everything is downloaded.
Only stdlib; talks to Colab through lm/colabx (Colab CLI with the dedicated ADC credentials).
"""
import argparse
import base64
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
R_DATA = "/content/ws/data/lm_v1"
CHUNK = "24M"
LOG = None


def log(*a):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def cx(args, timeout=900, retries=3, input_text=None):
    """Run a colab CLI command; returns (rc, stdout+stderr). Retries transient websocket failures."""
    out = ""
    for i in range(retries):
        try:
            p = subprocess.run([COLABX] + args, capture_output=True, text=True, timeout=timeout, input=input_text)
            out = p.stdout + p.stderr
            transient = ("Connection was lost" in out or "Service Unavailable" in out or "502" in out
                         or "503" in out or "Internal Server Error" in out)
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
    """Execute python on the VM kernel; returns stdout text or None."""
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


STATUS_CODE = r'''
import os, json
R = "%(res)s"
def alive(pidfile, needle):
    try:
        pid = int(open(pidfile).read()); os.kill(pid, 0)
        return needle in open(f"/proc/{pid}/cmdline").read()
    except Exception:
        return False
ext_p = "/content/ws/ext/external_v1.parquet"
st = {"runner_alive": alive(R + "/runner.pid", "runner.py"), "data_ready": os.path.exists("%(data)s/lm_data.npz"),
      "prep_alive": alive("/content/ws/prep.pid", "prep_data.py"),
      "ext_size": os.path.getsize(ext_p) if os.path.exists(ext_p) else 0,
      "all_done": os.path.exists(R + "/ALL_DONE"), "runs": {}}
if os.path.isdir(R):
    for n in sorted(os.listdir(R)):
        d = os.path.join(R, n)
        if os.path.isdir(d):
            st["runs"][n] = {f: [os.path.getsize(os.path.join(d, f)), os.path.getmtime(os.path.join(d, f))]
                             for f in os.listdir(d)}
print("STATUS_JSON:" + json.dumps(st))
'''


def remote_status():
    out = rexec(STATUS_CODE % {"res": R_RES, "data": R_DATA}, timeout=300)
    if not out:
        return None
    for line in out.splitlines():
        if line.startswith("STATUS_JSON:"):
            return json.loads(line[len("STATUS_JSON:"):])
    return None


def push_code():
    p = subprocess.run([sys.executable, str(HERE / "make_push.py"),
                        str(Path("~/.kaggle/access_token").expanduser()) + "=/root/.kaggle/access_token"],
                       capture_output=True, text=True, check=True)
    out = rexec(p.stdout, timeout=300)
    log("pushed code:", (out or "FAILED").strip()[-80:])
    return out is not None


def setup_session(plan):
    rc, out = cx(["install", "-s", SESSION, "rdkit", "kaggle"], timeout=900)
    log("install:", "ok" if rc == 0 else out[-300:])
    push_code()
    args = ["--root", "/content/ws", "--version", plan.get("data_version", "lm_v1"),
            "--n_variants", str(plan.get("n_variants", 8))]
    if plan.get("external"):
        lp = HERE.parent / plan["external"]
        rp = f"/content/ws/ext/{lp.name}"
        if lp.exists() and lp.stat().st_size > 0:
            ok = upload_file(lp, rp)
            log(f"uploaded cached external corpus {lp.name} ({lp.stat().st_size / 1e6:.0f} MB): {'ok' if ok else 'FAILED'}")
        else:
            log(f"external corpus {lp} not cached on Mac yet -> VM will build it via build_external.py")
        args += ["--external", rp, "--n_variants_ext", str(plan.get("n_variants_ext", 8))]
    log(f"launching data prep on VM {args} ...")
    rexec("import subprocess, os\nos.makedirs('/content/ws', exist_ok=True)\n"
          f"p = subprocess.Popen(['python', '-u', 'prep_data.py'] + {args!r}, cwd='/content/lm', "
          "stdout=open('/content/ws/prep.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)\n"
          "open('/content/ws/prep.pid', 'w').write(str(p.pid))\nprint('ok')")


def upload_file(local, remote):
    """Upload via chunks + remote concatenation (robust for large files)."""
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
        out = rexec(f"import os, glob\nos.makedirs(os.path.dirname({remote!r}), exist_ok=True)\n"
                    f"tmp = {remote!r} + '.part'\n"
                    f"with open(tmp, 'wb') as w:\n"
                    f"    for p in sorted(glob.glob({rdir!r} + '/part_*')):\n"
                    f"        w.write(open(p, 'rb').read())\n"
                    f"assert os.path.getsize(tmp) == {local.stat().st_size}\n"
                    f"os.replace(tmp, {remote!r})\nprint('assembled')")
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
    """Snapshot + split on the VM, download chunks, reassemble locally."""
    rdir = "/content/xfer_down"
    out = rexec(f"import os, shutil, subprocess\nshutil.rmtree({rdir!r}, ignore_errors=True)\nos.makedirs({rdir!r})\n"
                f"shutil.copy({remote!r}, {rdir!r} + '/snap')\n"
                f"print('SIZE', os.path.getsize({rdir!r} + '/snap'))\n"
                f"subprocess.run(['split', '-b', '{CHUNK}', {rdir!r} + '/snap', {rdir!r} + '/part_'], check=True)\n"
                f"os.remove({rdir!r} + '/snap')\nprint('PARTS', ' '.join(sorted(p for p in os.listdir({rdir!r}))))", timeout=600)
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
        tmp = local.with_suffix(".pt.dl")
        with open(tmp, "wb") as w:
            for p in parts:
                w.write((tmpd / p).read_bytes())
        if tmp.stat().st_size != snap_size:
            log(f"  size mismatch for {remote}")
            return False
        os.replace(tmp, local)
        return True
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


def restore_results(local_root, plan, remote_runs):
    """Upload what the VM is missing to resume: DONE + metrics.json of finished runs, model.pt of the unfinished run.
    Runs that already exist on the VM (DONE or model.pt) are left alone."""
    for run in plan["runs"]:
        ld = local_root / run["name"]
        rd = f"{R_RES}/{run['name']}"
        rfiles = remote_runs.get(run["name"], {})
        if "DONE" in rfiles or "model.pt" in rfiles:
            continue
        if (ld / "DONE").exists() and (ld / "metrics.json").exists():
            m = (ld / "metrics.json").read_bytes()
            rexec(f"import os, base64\nos.makedirs({rd!r}, exist_ok=True)\n"
                  f"open({rd!r} + '/metrics.json', 'wb').write(base64.b64decode({base64.b64encode(m).decode()!r}))\n"
                  f"open({rd!r} + '/DONE', 'w').write('ok')\nprint('ok')")
            for extra in ("selection.json", "progress.json"):
                if (ld / extra).exists():
                    b = (ld / extra).read_bytes()
                    rexec(f"import base64\nopen({rd!r} + '/{extra}', 'wb').write(base64.b64decode({base64.b64encode(b).decode()!r}))\nprint('ok')")
            log(f"restored finished run {run['name']}")
        elif (ld / "model.pt").exists():
            ok = upload_file(ld / "model.pt", f"{rd}/model.pt")
            log(f"restored checkpoint of {run['name']}: {'ok' if ok else 'FAILED'}")
            if (ld / "best.pt").exists():
                ok = upload_file(ld / "best.pt", f"{rd}/best.pt")
                log(f"restored best.pt of {run['name']}: {'ok' if ok else 'FAILED'}")


def start_runner(plan_file):
    push_code()
    code = (
        "import subprocess, os\n"
        f"os.makedirs({R_RES!r}, exist_ok=True)\n"
        "p = subprocess.Popen(['python', '-u', 'runner.py', '--plan', "
        f"'/content/lm/{Path(plan_file).name}', '--data', {R_DATA!r}, '--out', {R_RES!r}], cwd='/content/lm', "
        f"stdout=open({R_RES!r} + '/runner.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)\n"
        f"open({R_RES!r} + '/runner.pid', 'w').write(str(p.pid))\nprint('runner pid', p.pid)\n")
    log("start runner:", (rexec(code) or "FAILED").strip()[-60:])


def main():
    global LOG, R_RES, R_DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--ckpt_every", type=float, default=30.0, help="minutes between checkpoint downloads of the active run")
    ap.add_argument("--keep_session", action="store_true")
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    name = Path(a.plan).stem
    R_RES = f"/content/results/{name}"
    R_DATA = f"/content/ws/data/{plan.get('data_version', 'lm_v1')}"
    local_root = HERE.parent / "results" / name
    local_root.mkdir(parents=True, exist_ok=True)
    LOG = local_root / "orchestrator.log"
    log(f"orchestrator start | plan {name} | runs {[r['name'] for r in plan['runs']]}")
    last_ckpt_dl = {}
    restored = False
    while True:
        try:
            if not session_alive():
                log("no live session -> (re)creating")
                if not create_session():
                    log("could not get a GPU; retrying later")
                    time.sleep(a.interval)
                    continue
                setup_session(plan)
                restored = False
            st = remote_status()
            if st is None:
                log("status failed; retry next round")
                time.sleep(60)
                continue
            if plan.get("external") and st.get("ext_size", 0) > 0:
                lp = HERE.parent / plan["external"]
                if not lp.exists() or lp.stat().st_size == 0:
                    rp = f"/content/ws/ext/{lp.name}"
                    log(f"caching built external corpus {lp.name} ({st['ext_size'] / 1e6:.0f} MB) to Mac ...")
                    if download_large(rp, lp, st["ext_size"]):
                        log(f"  cached external corpus -> {lp}")
            if not st["data_ready"]:
                download_small("/content/ws/prep.log", local_root / "prep.log")
                if not st["prep_alive"]:
                    log("data missing and prep not running -> pushing code and starting prep")
                    setup_session(plan)
                else:
                    log("waiting for data prep ...")
                time.sleep(120)
                continue
            if not (local_root / "data_meta.json").exists():
                download_small("/content/ws/prep.log", local_root / "prep.log")
                download_small(f"{R_DATA}/meta.json", local_root / "data_meta.json")
            if not restored and not st["runner_alive"] and not st["all_done"]:
                push_code()
                restore_results(local_root, plan, st["runs"])
                restored = True
                st = remote_status() or st
            if not st["runner_alive"] and not st["all_done"]:
                start_runner(a.plan)
            # ---- sync results down ----
            download_small(f"{R_RES}/runner.log", local_root / "runner.log")
            for run, files in st["runs"].items():
                ld = local_root / run
                for f in ("progress.json", "metrics.json", "selection.json", "DONE"):
                    if f in files:
                        lf = ld / f
                        if not lf.exists() or f == "progress.json":
                            download_small(f"{R_RES}/{run}/{f}", lf)
                for fname, marker in (("model.pt", ".model_mtime"), ("best.pt", ".best_mtime")):
                    if fname not in files:
                        continue
                    size, mtime = files[fname]
                    done = "DONE" in files
                    due = time.time() - last_ckpt_dl.get((run, fname), 0) > a.ckpt_every * 60
                    have = (ld / marker).exists() and (ld / marker).read_text() == str(mtime)
                    if not have and (done or due):
                        log(f"downloading {run}/{fname} ({size / 1e6:.0f} MB) ...")
                        if download_large(f"{R_RES}/{run}/{fname}", ld / fname, size):
                            (ld / marker).write_text(str(mtime))
                            last_ckpt_dl[(run, fname)] = time.time()
                            log(f"  ok -> {ld / fname}")
            summary = []
            for run in plan["runs"]:
                pj = local_root / run["name"] / "progress.json"
                if pj.exists():
                    h = json.load(open(pj))
                    if h:
                        summary.append(f"{run['name']}: {h[-1]['train_min']:.0f}min obj {h[-1]['objective']:.4f}"
                                       f"{' DONE' if (local_root / run['name'] / 'DONE').exists() else ''}")
            log("status | runner " + ("alive" if st["runner_alive"] else "DOWN") + " | " + " | ".join(summary))
            if st["all_done"]:
                pending = []
                for run, files in st["runs"].items():
                    for fname, marker in (("model.pt", ".model_mtime"), ("best.pt", ".best_mtime")):
                        if fname in files:
                            mk = local_root / run / marker
                            if not mk.exists() or mk.read_text() != str(files[fname][1]):
                                pending.append(f"{run}/{fname}")
                if not pending:
                    log("plan finished and all results downloaded")
                    if not a.keep_session:
                        cx(["stop", "-s", SESSION], timeout=300)
                        log("session stopped")
                    break
        except Exception as e:  # never die overnight
            log(f"orchestrator error: {e!r}")
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
