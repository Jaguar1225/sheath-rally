#!/usr/bin/env bash
# One-time setup on a Linux box (lab PC, community server or a cloud VM): checks node, makes .venv, installs, self-tests.
#   bash setup.sh            then   .venv/bin/python train.py --name fi1-a --stages fi1
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v node >/dev/null; then
  echo "node (18 or newer) is needed. On Ubuntu/Debian:  curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash - && sudo apt-get install -y nodejs"
  exit 1
fi
NV=$(node -p 'process.versions.node.split(".")[0]')
[ "$NV" -ge 18 ] || { echo "node $NV is too old (need 18+)"; exit 1; }
PY=${PYTHON:-python3}
$PY -c 'import sys; assert sys.version_info >= (3, 10), "python 3.10+ needed"'
[ -d .venv ] || $PY -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt
echo '{"cmd":"init","n":2,"stages":["fi1"]}
{"cmd":"reset"}' | node worker.js | head -c 120; echo
.venv/bin/python - <<'PY'
import time, numpy as np
from rally_env import RallyVecEnv
env = RallyVecEnv(8, 1, ["fi1"]); env.reset(); t = time.time()
for _ in range(300): env.step(np.random.uniform(-1, 1, (8, 4)).astype("float32"))
print(f"ok: {int(2400 / (time.time() - t))} decisions/s per game process; cores here: {__import__('os').cpu_count()}")
env.close()
PY
echo "ready. Example:  nohup .venv/bin/python train.py --name all-a --stages all --steps 30000000 --envs 64 --workers \$(( \$(nproc) - 1 )) > all-a.out 2>&1 &"
