#!/usr/bin/env bash
# Start command of the image.
# Without UV_OVERRIDE, it runs the command at once with the packages of the image in $APP_DIR/.venv.
# With UV_OVERRIDE, it installs the locked requirements of the image with the overrides into $DATA_DIR/venv,
# and runs the command from that venv. uv reads UV_EXTRA_INDEX_URL and the other UV_* variables by itself.
set -euo pipefail

if [[ -n "${UV_OVERRIDE:-}" && ! -f "${UV_OVERRIDE}" ]]; then
  echo "WARNING: UV_OVERRIDE file not found: ${UV_OVERRIDE}. The server starts with the packages of the image." >&2
  unset UV_OVERRIDE
fi

if [[ -n "${UV_OVERRIDE:-}" ]]; then
  venv="${DATA_DIR}/venv"
  echo "UV_OVERRIDE is ${UV_OVERRIDE}. Installing the packages into ${venv}." >&2

  if [[ ! -x "${venv}/bin/python" ]]; then
    uv venv --allow-existing --python /usr/local/bin/python3 "${venv}"
  fi

  # With the exact versions of the lock, uv must look for each version on all indexes.
  # uv skips the packages that are already installed with the right version, so a restart installs nothing.
  uv pip install \
    --python "${venv}" \
    --index-strategy "${UV_INDEX_STRATEGY:-unsafe-best-match}" \
    --requirements "${APP_DIR}/locked/${DEVICE}.txt" \
    --overrides "${UV_OVERRIDE}" \
    "${APP_DIR}"/locked/ha_ukrainian_stt-*.whl

  export VIRTUAL_ENV="${venv}"
  export PATH="${venv}/bin:${PATH}"
fi

exec "$@"
