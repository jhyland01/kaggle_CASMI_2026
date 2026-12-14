#!/bin/zsh
# One-command Colab G4/A100 launcher for the 2-Arm Looped-AttnRes / mHC / Ouro De-Novo Pilot.
# Run directly from your local macOS terminal (outside any sandbox WebSocket proxy):
#   bash lm/run_loop_pilot_colab.sh
#
# Safety:
#   - Automatically stops the Colab VM on exit / error / Ctrl+C so zero compute units leak.
#   - Saves all pilot metrics & FP16 checkpoints to results/loop_attnres_pilot/.
set -euo pipefail

ROOT="${CASMI_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
SCR="${CASMI_SCRATCH:-$ROOT/scratch}"
COLAB="$ROOT/lm/colabx"
SESS="casmi_loop"
OUT_LOCAL="$ROOT/results/loop_attnres_pilot"
mkdir -p "$OUT_LOCAL"

cleanup() {
  echo ""
  echo "[cleanup] Stopping Colab session '$SESS' to prevent idle CU burn..."
  "$COLAB" stop -s "$SESS" >/dev/null 2>&1 || true
  "$COLAB" usage || true
}
trap cleanup EXIT INT TERM

echo "=== [1/5] Packing latest code bundle ==="
mkdir -p "$SCR/colab_loop_stage/lm"
cp "$ROOT/lm/"{common.py,model.py,kmd_vernier.py,s2s_prep.py,s2s_train.py,dca_residual.py,dca_pilot_train.py,loop_attnres_model.py,loop_attnres_pilot.py} "$SCR/colab_loop_stage/lm/"
cp "$SCR/forbidden_keys.json" "$SCR/colab_loop_stage/forbidden_keys.json"
tar -czf "$SCR/casmi_loop_code.tar.gz" -C "$SCR/colab_loop_stage" lm forbidden_keys.json

echo "=== [2/5] Provisioning fastest available Colab GPU (G4 -> A100 -> H100 -> L4) ==="
"$COLAB" stop -s "$SESS" >/dev/null 2>&1 || true
"$COLAB" new --gpu G4 -s "$SESS" \
  || "$COLAB" new --gpu A100 -s "$SESS" \
  || "$COLAB" new --gpu H100 -s "$SESS" \
  || "$COLAB" new --gpu L4 -s "$SESS"

echo "=== [3/5] Uploading code bundle & Kaggle token ==="
"$COLAB" upload -s "$SESS" "$SCR/casmi_loop_code.tar.gz" /content/casmi_loop_code.tar.gz
"$COLAB" upload -s "$SESS" "$HOME/.kaggle/access_token" /content/.kaggle_tok

echo "=== [4/5] Bootstrapping & launching 2-arm pilot (1,200 steps, seed=42) ==="
"$COLAB" exec -s "$SESS" --timeout 300 -f "$SCR/colab_loop_bootstrap.py"

echo "=== Monitoring remote training (live tail every 60s) ==="
POLL_PY="$SCR/_colab_poll_loop.py"
cat <<'EOF' > "$POLL_PY"
from pathlib import Path
import os
p = Path("/content/loop_pilot_master.log")
lines = p.read_text(errors="replace").replace("\r", "\n").splitlines() if p.exists() else []
print("\n".join(lines[-25:]))
alive = False
pid_f = Path("/content/loop_pilot.pid")
if pid_f.exists():
    try:
        os.kill(int(pid_f.read_text().strip()), 0)
        alive = True
    except Exception:
        alive = False
done = Path("/content/results/loop_attnres_pilot/ALL_DONE.flag").exists()
print(f"__STATUS__ alive={alive} done={done}")
EOF

while true; do
  sleep 60
  echo "--- $(date -u '+%H:%M:%S UTC') ---"
  OUT=$("$COLAB" exec -s "$SESS" --timeout 60 -f "$POLL_PY" 2>&1 || true)
  echo "$OUT" | tail -n 28
  if echo "$OUT" | grep -q "__STATUS__ alive=False done=True"; then
    echo "=== Pilot finished cleanly! ==="
    break
  fi
  if echo "$OUT" | grep -q "__STATUS__ alive=False done=False"; then
    echo "=== Remote process stopped without ALL_DONE.flag — downloading master log ==="
    break
  fi
done

echo "=== [5/5] Downloading results & checkpoints to $OUT_LOCAL ==="
"$COLAB" download -s "$SESS" /content/loop_pilot_master.log "$OUT_LOCAL/loop_pilot_master.log" || true
"$COLAB" download -s "$SESS" /content/results/loop_attnres_pilot/pilot_results.json "$OUT_LOCAL/pilot_results.json" || true
"$COLAB" download -s "$SESS" /content/results/loop_attnres_pilot/arm1_loop_enc_attnres/summary.json "$OUT_LOCAL/arm1_summary.json" || true
"$COLAB" download -s "$SESS" /content/results/loop_attnres_pilot/arm1_loop_enc_attnres/arm1_loop_enc_attnres_fp16.pt "$OUT_LOCAL/arm1_loop_enc_attnres_fp16.pt" || true
"$COLAB" download -s "$SESS" /content/results/loop_attnres_pilot/arm2_loop_enc_dec_mhc_ouro/summary.json "$OUT_LOCAL/arm2_summary.json" || true
"$COLAB" download -s "$SESS" /content/results/loop_attnres_pilot/arm2_loop_enc_dec_mhc_ouro/arm2_loop_enc_dec_mhc_ouro_fp16.pt "$OUT_LOCAL/arm2_loop_enc_dec_mhc_ouro_fp16.pt" || true

ls -lh "$OUT_LOCAL"
echo "=== DONE! (trap will now stop Colab session '$SESS') ==="
