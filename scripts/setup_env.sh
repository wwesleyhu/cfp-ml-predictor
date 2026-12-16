#!/usr/bin/env bash
# Create the project virtualenv and install cfbm + dev dependencies (pinned in requirements.lock).
# Usage: bash scripts/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if command -v uv >/dev/null 2>&1; then
  [[ -x .venv/bin/python ]] || uv venv --python 3.13 .venv   # reuse an existing venv
  uv pip install --python .venv/bin/python -r requirements.lock
  uv pip install --python .venv/bin/python --no-deps -e .
else
  [[ -x .venv/bin/python ]] || python3 -m venv .venv
  .venv/bin/pip install -r requirements.lock
  .venv/bin/pip install --no-deps -e .
fi

# macOS + Python >= 3.13: .pth files with the `hidden` flag are skipped, which breaks the
# editable install. Clear the flag (harmless elsewhere). ./cfbm and pytest do not depend on it.
if [[ "$(uname)" == "Darwin" ]]; then
  find .venv -name "*.pth" -exec chflags nohidden {} + 2>/dev/null || true
fi

.venv/bin/python -c "import sys; sys.path.insert(0, 'src'); import cfbm; print('cfbm', cfbm.__version__, 'ready')"
