#!/usr/bin/env python3
"""Bundle local lm/*.py (+ optional extra files) into one python snippet that recreates them on the Colab VM.
Usage: python3 lm/make_push.py > /tmp/push.py ; lm/colabx exec -s casmi -f /tmp/push.py
"""
import base64
import glob
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
files = {f"/content/lm/{os.path.basename(p)}": p
         for p in sorted(glob.glob(os.path.join(here, "*.py")) + glob.glob(os.path.join(here, "*.json")))}
for extra in sys.argv[1:]:  # "local_path=remote_path"
    lp, rp = extra.split("=", 1)
    files[rp] = os.path.expanduser(lp)
print("import base64, os")
for rp, lp in files.items():
    b = base64.b64encode(open(lp, "rb").read()).decode()
    print(f"os.makedirs(os.path.dirname({rp!r}), exist_ok=True); open({rp!r}, 'wb').write(base64.b64decode({b!r}))")
print("os.chmod('/root/.kaggle/access_token', 0o600) if os.path.exists('/root/.kaggle/access_token') else None")
print(f"print('pushed', {len(files)}, 'files')")

