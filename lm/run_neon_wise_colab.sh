#!/bin/zsh
# Battle-tested Colab A100/H100/L4 launcher for Day-9 Triple NEON WiSE-FT
# (`FragDiff-v2 -> v3`, `CrossAttn-v3 -> v4`, `MolGraph-2D v2 -> v3` on 1.07M spotless spectra)
# - Includes 120s keepalive `exec` heartbeat (prevents Colab's 25-min idle reaper!)
# - Auto-syncs live logs, history JSONs, and every finished `*_wise_fp16.pt` locally to results/neon_wise_v3/
# - Auto-stops the Colab GPU on exit so zero CU is ever wasted!
set -euo pipefail

ROOT="${CASMI_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
SCR="${CASMI_SCRATCH:-$ROOT/scratch}"
COLAB="$ROOT/lm/colabx"
SESS="casmi_neonwise"
OUT_LOCAL="$ROOT/results/neon_wise_v3"
CODE_TB="$SCR/neon_wise_code.tar.gz"
KEEP_ALIVE="${KEEP_ALIVE:-0}"
TMP_TOK=""
mkdir -p "$OUT_LOCAL"

exec > >(tee -a "$OUT_LOCAL/launcher_local.log") 2>&1

echo "============================================================"
echo "Day-9 Triple NEON WiSE-FT Launcher $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "============================================================"

cleanup() {
  if [ -n "$TMP_TOK" ] && [ -f "$TMP_TOK" ]; then
    rm -f "$TMP_TOK"
  fi
  if [ "$KEEP_ALIVE" = "1" ]; then
    echo "[cleanup] KEEP_ALIVE=1 set — leaving '$SESS' running."
    "$COLAB" usage || true
    return
  fi
  echo "[cleanup] Stopping Colab session '$SESS' to prevent idle CU burn..."
  "$COLAB" stop -s "$SESS" >/dev/null 2>&1 || true
  "$COLAB" usage || true
}
trap cleanup EXIT INT TERM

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
    echo "WARN: Attempt $n/$tries failed — retrying in 8s..."
    sleep 8
    n=$((n + 1))
  done
}

echo "=== [1/4] Provisioning Colab GPU (A100 -> H100 -> L4) ==="
"$COLAB" stop -s "$SESS" >/dev/null 2>&1 || true
ALLOC=""
for gpu in A100 H100 L4; do
  echo "  Trying $gpu..."
  if "$COLAB" start -s "$SESS" --gpu "$gpu"; then
    ALLOC="$gpu"
    break
  fi
done
if [ -z "$ALLOC" ]; then
  echo "ERROR: No Colab GPU (A100/H100/L4) available right now."
  exit 1
fi
echo "=== Allocated $ALLOC! Waiting 8s for Jupyter server warmup ==="
sleep 8

echo "=== [2/4] Uploading 279KB code+eval bundle & Kaggle token ==="
retry_cmd 3 60 "$COLAB" upload -s "$SESS" "$CODE_TB" /content/neon_wise_code.tar.gz
TMP_TOK="$(mktemp)"
chmod 600 "$TMP_TOK"
printf "%s" "${KAGGLE_API_TOKEN:?Set KAGGLE_API_TOKEN in environment}" > "$TMP_TOK"
retry_cmd 3 60 "$COLAB" upload -s "$SESS" "$TMP_TOK" /content/.kaggle_tok
rm -f "$TMP_TOK"; TMP_TOK=""

echo "=== [3/4] Launching detached Triple NEON WiSE-FT ==="
retry_cmd 5 180 "$COLAB" exec -s "$SESS" --timeout 160 -f "$SCR/colab_neon_wise_bootstrap.py"

POLL_PY="$SCR/_colab_poll_neon_wise.py"
cat <<'EOF' > "$POLL_PY"
from pathlib import Path
import os
p = Path("/content/neon_wise_master.log")
lines = p.read_text(errors="replace").replace("\r", "\n").splitlines() if p.exists() else []
print("\n".join(lines[-20:]))
alive = False
pid_f = Path("/content/neon_wise.pid")
if pid_f.exists():
    try:
        os.kill(int(pid_f.read_text().strip()), 0)
        alive = True
    except Exception:
        alive = False
res = Path("/content/results/neon_wise_v3")
pts = sorted(f.name for f in res.glob("*_wise_fp16.pt")) if res.exists() else []
done = (res / "ALL_DONE.flag").exists()
print(f"__STATUS__ alive={alive} done={done} ckpts={pts}")
EOF

echo "=== [4/4] Live monitoring (120s heartbeat prevents idle reaper + auto-syncs checkpoints!) ==="
echo "Leave this terminal tab open — it will stop the GPU automatically when done."
SYNC=0
while true; do
  sleep 120
  SYNC=$((SYNC + 1))
  echo "--- $(date -u '+%H:%M:%S UTC') [heartbeat #$SYNC] ---"
  OUT=$(run_with_timeout 75 "$COLAB" exec -s "$SESS" --timeout 60 -f "$POLL_PY" 2>&1 || true)
  echo "$OUT" | tail -n 22

  run_with_timeout 60 "$COLAB" download -s "$SESS" /content/neon_wise_master.log "$OUT_LOCAL/neon_wise_master.log" >/dev/null 2>&1 || true
  for hfn in history_fragdiff_full.json history_crossattn_full.json history_molgraph_full.json; do
    run_with_timeout 45 "$COLAB" download -s "$SESS" "/content/results/neon_wise_v3/$hfn" "$OUT_LOCAL/$hfn" >/dev/null 2>&1 || true
  done
  for cfn in fragdiff_v3_wise_fp16.pt cross_attn_v4_wise_fp16.pt molgraph_2d_v3_wise_fp16.pt; do
    if echo "$OUT" | grep -q "$cfn"; then
      run_with_timeout 120 "$COLAB" download -s "$SESS" "/content/results/neon_wise_v3/$cfn" "$OUT_LOCAL/$cfn" >/dev/null 2>&1 || true
    fi
  done

  if echo "$OUT" | grep -q "__STATUS__ alive=False" && echo "$OUT" | grep -q "done=True"; then
    echo "=== DAY-9 TRIPLE NEON WiSE-FT COMPLETE! ==="
    break
  fi
  if echo "$OUT" | grep -q "__STATUS__ alive=False" && echo "$OUT" | grep -q "done=False"; then
    echo "=== Remote process exited without ALL_DONE.flag — syncing final artifacts & stopping GPU ==="
    break
  fi
done

echo "=== Final checkpoint sync to $OUT_LOCAL ==="
for fn in \
  fragdiff_v3_wise_fp16.pt fragdiff_v3_rawft_fp16.pt \
  cross_attn_v4_wise_fp16.pt cross_attn_v4_rawft_fp16.pt \
  molgraph_2d_v3_wise_fp16.pt molgraph_2d_v3_rawft_fp16.pt \
  history_fragdiff_full.json history_crossattn_full.json history_molgraph_full.json \
  ALL_DONE.flag; do
  run_with_timeout 120 "$COLAB" download -s "$SESS" "/content/results/neon_wise_v3/$fn" "$OUT_LOCAL/$fn" >/dev/null 2>&1 || true
done
ls -lh "$OUT_LOCAL"
echo "=== ALL DONE! ==="
