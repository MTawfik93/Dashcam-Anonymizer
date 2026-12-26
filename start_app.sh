#!/usr/bin/env bash
# Start the web app and open it in the browser: ./start_app.sh
#
# Uses, in this order: $PYTHON, a virtual environment in .venv, the conda environment $CONDA_ENV_NAME
# (default: cvport), or whatever `python` is active. Stop the app with Ctrl+C.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

env_name="${CONDA_ENV_NAME:-cvport}"
candidates=("${PYTHON:-}" .venv/Scripts/python.exe .venv/bin/python)
for base in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3"; do
    candidates+=("$base/envs/$env_name/python.exe" "$base/envs/$env_name/bin/python")
done
candidates+=(python3 python)

python=""
for candidate in "${candidates[@]}"; do
    if [[ -n "$candidate" ]] && "$candidate" -c "import cv2, gradio, onnxruntime, open_image_models" 2>/dev/null; then
        python="$candidate"
        break
    fi
done
if [[ -z "$python" ]]; then
    echo "No Python environment with the app's dependencies was found. Install them with:" >&2
    echo "    python -m venv .venv && .venv/Scripts/python -m pip install -e '.[app]'   # Linux/macOS: .venv/bin/python" >&2
    exit 1
fi
command -v ffmpeg >/dev/null || echo "Warning: ffmpeg is not on PATH, so results will have no audio." >&2

echo "Using $python"
echo "Starting the web app. The browser opens when it is ready; press Ctrl+C here to stop."
exec "$python" app.py --open
