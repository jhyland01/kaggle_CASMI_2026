#!/bin/zsh
# One-command Colab A100/L4 launcher for `AtomPeak-RegioXL v2` (Physics-Grounded)
# - Uploads ONLY a ~25KB code tarball (<1s — zero upload timeout!)
# - Pulls 393MB zero-leakage shard on Colab from private Kaggle dataset in ~3s
# - Hard OS timeout wrapper on EVERY poll/download so hung websockets NEVER stall the monitor!
#
# Run:
#   bash lm/run_atompeak_regioxl_colab.sh
set -euo pipefail

ROOT="${CASMI_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
SCR="${CASMI_SCRATCH:-$ROOT/scratch}"
COLAB="$ROOT/lm/colabx"
SESS="casmi_regioxl_v2"
OUT_LOCAL="$ROOT/results/atompeak_regioxl_v2"
CODE_TB="$SCR/regioxl_code.tar.gz"
KEEP_ALIVE="${KEEP_ALIVE:-0}"
TMP_TOK=""
mkdir -p "$OUT_LOCAL"

exec > >(tee -a "$OUT_LOCAL/launcher_local.log") 2>&1

echo "============================================================"
echo "AtomPeak-RegioXL v2 Colab Launcher $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "============================================================"

cleanup() {
  if [ -n "$TMP_TOK" ] && [ -f "$TMP_TOK" ]; then
    rm -f "$TMP_TOK"
  fi
  if [ "$KEEP_ALIVE" = "1" ]; then
    echo ""
    echo "[cleanup] KEEP_ALIVE=1 set — leaving Colab session '$SESS' running."
    "$COLAB" usage || true
    return
  fi
  echo ""
  echo "[cleanup] Stopping Colab session '$SESS' to prevent idle CU burn..."
  "$COLAB" stop -s "$SESS" >/dev/null 2>&1 || true
  "$COLAB" usage || true
}
trap cleanup EXIT INT TERM

# Hard OS-level timeout helper (prevents hung colab websockets from blocking the monitor!)
run_with_timeout() {
  local secs="$1"; shift
  python3 - "$secs" "$@" <<'PY'
import subprocess, sys
secs = int(sys.argv[1])
cmd = sys.argv[2:]
try:
    r = subprocess.run(cmd, timeout=secs)
    sys.exit(r.returncode)
except subprocess.TimeoutExpired:
    print(f"[hard-timeout] Command exceeded {secs}s and was killed cleanly.", flush=True)
    sys.exit(124)
PY
}

retry_cmd() {
  local tries="$1"; local secs="$2"; shift 2
  local n=1
  while true; do
    if run_with_timeout "$secs" "$@"; then
      return 0
    fi
    if [ "$n" -ge "$tries" ]; then
      echo "ERROR: Command failed after $tries attempts: $*"
      return 1
    fi
    echo "WARN: Attempt $n/$tries failed — retrying in 10s..."
    sleep 10
    n=$((n + 1))
  done
}

if [ ! -f "$CODE_TB" ]; then
  echo "ERROR: Code tarball missing: $CODE_TB"
  exit 1
fi
echo "=== [1/4] Tiny code bundle ready ==="
ls -lh "$CODE_TB"

echo "=== [2/4] Provisioning Colab GPU (GPU_PREF=${GPU_PREF:-auto}: A100 -> L4) ==="
"$COLAB" stop -s "$SESS" >/dev/null 2>&1 || true
if [ "${GPU_PREF:-auto}" = "L4" ] || [ "${GPU_PREF:-auto}" = "l4" ]; then
  "$COLAB" new --gpu L4 -s "$SESS"
else
  "$COLAB" new --gpu A100 -s "$SESS" || "$COLAB" new --gpu L4 -s "$SESS"
fi

echo "Waiting 8s for remote Jupyter server to settle..."
sleep 8

echo "=== [3/4] Uploading ~25KB code tarball & secure token (<2 seconds!) ==="
retry_cmd 3 60 "$COLAB" upload -s "$SESS" "$CODE_TB" /content/regioxl_code.tar.gz

TMP_TOK="$(mktemp)"
chmod 600 "$TMP_TOK"
printf "%s" "${KAGGLE_API_TOKEN:?Set KAGGLE_API_TOKEN in environment}" > "$TMP_TOK"
retry_cmd 3 60 "$COLAB" upload -s "$SESS" "$TMP_TOK" /content/.kaggle_tok
rm -f "$TMP_TOK"; TMP_TOK=""

echo "=== [4/4] Bootstrapping (3s Kaggle datacenter pull -> Phase-1 CV -> Phase-2 Full Refit) ==="
retry_cmd 4 180 "$COLAB" exec -s "$SESS" --timeout 160 -f "$SCR/colab_regioxl_bootstrap.py"

POLL_PY="$SCR/_colab_poll_regioxl_v2.py"
cat <<'EOF' > "$POLL_PY"
from pathlib import Path
import os
p = Path("/content/regioxl_master.log")
lines = p.read_text(errors="replace").replace("\r", "\n").splitlines() if p.exists() else []
print("\n".join(lines[-24:]))
alive = False
pid_f = Path("/content/regioxl.pid")
if pid_f.exists():
    try:
        os.kill(int(pid_f.read_text().strip()), 0)
        alive = True
    except Exception:
        alive = False
cv_done = Path("/content/results/atompeak_regioxl_v2/CV_DONE.flag").exists()
done = Path("/content/results/atompeak_regioxl_v2/ALL_DONE.flag").exists()
print(f"__STATUS__ alive={alive} cv_done={cv_done} done={done}")
EOF

SYNC_COUNT=0
CV_PULLED=0
echo "=== Live monitoring (hard-timeout poll + local sync every 120s) ==="
while true; do
  sleep 120
  SYNC_COUNT=$((SYNC_COUNT + 1))
  echo "--- $(date -u '+%H:%M:%S UTC') [sync #$SYNC_COUNT] ---"
  OUT=$(run_with_timeout 75 "$COLAB" exec -s "$SESS" --timeout 60 -f "$POLL_PY" 2>&1 || true)
  echo "$OUT" | tail -n 26

  run_with_timeout 60 "$COLAB" download -s "$SESS" /content/regioxl_master.log "$OUT_LOCAL/regioxl_master.log" >/dev/null 2>&1 || true
  run_with_timeout 60 "$COLAB" download -s "$SESS" /content/results/atompeak_regioxl_v2/history_cv.json "$OUT_LOCAL/history_cv.json" >/dev/null 2>&1 || true
  run_with_timeout 60 "$COLAB" download -s "$SESS" /content/results/atompeak_regioxl_v2/history_full.json "$OUT_LOCAL/history_full.json" >/dev/null 2>&1 || true

  if [ "$CV_PULLED" = "0" ] && echo "$OUT" | grep -q "cv_done=True"; then
    echo "=== Phase-1 CV finished! Backing up atompeak_regioxl_v2_cv_best_fp16.pt locally... ==="
    retry_cmd 3 120 "$COLAB" download -s "$SESS" /content/results/atompeak_regioxl_v2/atompeak_regioxl_v2_cv_best_fp16.pt "$OUT_LOCAL/atompeak_regioxl_v2_cv_best_fp16.pt" || true
    run_with_timeout 60 "$COLAB" download -s "$SESS" /content/results/atompeak_regioxl_v2/CV_DONE.flag "$OUT_LOCAL/CV_DONE.flag" >/dev/null 2>&1 || true
    CV_PULLED=1
  fi

  if echo "$OUT" | grep -q "__STATUS__ alive=False" && echo "$OUT" | grep -q "done=True"; then
    echo "=== AtomPeak-RegioXL v2 Phase 1 + Phase 2 COMPLETE! ==="
    break
  fi
  if echo "$OUT" | grep -q "__STATUS__ alive=False" && echo "$OUT" | grep -q "done=False"; then
    echo "=== Remote process exited without ALL_DONE.flag — downloading artifacts & log ==="
    break
  fi
done

echo "=== Downloading all final checkpoints & telemetry to $OUT_LOCAL ==="
for fn in \
  atompeak_regioxl_v2_cv_best_fp16.pt \
  atompeak_regioxl_v2_cv_last_ema_fp16.pt \
  atompeak_regioxl_v2_full_best_fp16.pt \
  atompeak_regioxl_v2_full_last_ema_fp16.pt \
  history_cv.json \
  history_full.json \
  CV_DONE.flag \
  ALL_DONE.flag; do
  run_with_timeout 120 "$COLAB" download -s "$SESS" "/content/results/atompeak_regioxl_v2/$fn" "$OUT_LOCAL/$fn" >/dev/null 2>&1 || true
done
run_with_timeout 60 "$COLAB" download -s "$SESS" /content/regioxl_master.log "$OUT_LOCAL/regioxl_master.log" >/dev/null 2>&1 || true
ls -lh "$OUT_LOCAL"
echo "=== DONE! ==="
