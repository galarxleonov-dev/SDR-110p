#!/bin/sh
# Downloads a private copy of Python if needed, then starts SDR-110p.
set -e
cd "$(dirname "$0")"
export UV_PYTHON_INSTALL_DIR="$PWD/.python"
UV="$PWD/.uv/uv"
if [ ! -x "$UV" ]; then
    echo "Downloading the uv installer tool ..."
    curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$PWD/.uv" sh
fi
if ! .venv/bin/python -c 'import sys, pip; sys.exit(not (3,11)<=sys.version_info[:2]<=(3,13))' 2>/dev/null; then
    echo "Downloading Python 3.12 ..."
    "$UV" venv --clear --seed --managed-python --python 3.12 .venv
fi
exec .venv/bin/python run.py "$@"
