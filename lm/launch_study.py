import os, shutil, subprocess, time
ROOT = "/content/drive/MyDrive/kaggle/casmi-2026"
OUT = f"{ROOT}/results/study_v3"
LOG = "/content/ws/study.log"
PIDF = "/content/ws/study.pid"
os.makedirs(OUT, exist_ok=True)


def alive():
    try:
        pid = int(open(PIDF).read())
        os.kill(pid, 0)
        return open(f"/proc/{pid}/cmdline").read().find("study.py") >= 0
    except Exception:
        return False


if not alive():
    p = subprocess.Popen(
        ["python", "-u", "study.py", "--data", "/content/ws/data/lm_v1", "--out", OUT,
         "--hours", "9.5", "--trial_minutes", "15", "--final_minutes", "90"],
        cwd="/content/lm", stdout=open(LOG, "a"), stderr=subprocess.STDOUT, start_new_session=True)
    open(PIDF, "w").write(str(p.pid))
    print("study started pid", p.pid, flush=True)
else:
    print("study already running pid", open(PIDF).read(), flush=True)
time.sleep(5)
# keeper: keeps the kernel busy (VM liveness) and mirrors the log to Drive every minute
while True:
    try:
        shutil.copy(LOG, f"{OUT}/study.log")
    except Exception as e:
        print("log copy failed", e, flush=True)
    if not alive():
        print("study process exited", flush=True)
        break
    time.sleep(60)
