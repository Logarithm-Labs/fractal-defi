#!/usr/bin/env bash
#
# Smoke-test the wheel before release.
#
#   1. Build a fresh wheel + sdist via ``python -m build``.
#   2. Create a throwaway venv (so we don't touch the dev environment).
#   3. Install the wheel ALONE (no editable repo on path) into the
#      throwaway venv, plus pytest + pytest-timeout for the test run.
#   4. Run the public-API import smoke (``imports.py``).
#   5. Run the closed-form runtime smoke (``runtime.py``).
#   6. Run the offline core test suite against the installed wheel
#      (``pytest -m core --override-ini "pythonpath="`` so the repo's
#      editable copy doesn't shadow the wheel-installed package).
#   7. Tear down the throwaway venv.
#
# Exit code: 0 on success, non-zero (and noisy) on first failure.
#
# Usage:
#   bash scripts/smoke/run.sh                   # build + smoke + tests
#   SKIP_BUILD=1 bash scripts/smoke/run.sh      # reuse existing dist/*.whl
#   SKIP_TESTS=1 bash scripts/smoke/run.sh      # imports + runtime only
#   KEEP_VENV=1  bash scripts/smoke/run.sh      # don't tear down (debug)
#
# After an upload, smoke the PUBLISHED package instead of a local wheel
# (no build; fractal-defi comes from the index with --no-deps, its
# dependencies from PyPI, so a TestPyPI look-alike cannot shadow them):
#   FROM_INDEX=https://test.pypi.org/simple/ SMOKE_VERSION=1.4.0 bash scripts/smoke/run.sh
#   FROM_INDEX=https://pypi.org/simple/      SMOKE_VERSION=1.4.0 bash scripts/smoke/run.sh
#
# ``SMOKE_PYTHON`` picks the interpreter of the throwaway venv (default:
# the build interpreter). Run it on both supported bounds, e.g.
# ``SMOKE_PYTHON=python3.10`` and ``SMOKE_PYTHON=python3.13``.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SMOKE_VENV="${SMOKE_VENV:-/tmp/fractal-smoke-$$}"

# Build needs ``build`` + ``twine`` installed. Use the dev venv if it
# exists (where ``[dev]`` extras live), else fall back to system
# ``python3`` (caller is expected to have ``build`` available).
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$REPO_ROOT/venv/bin/python" ]]; then
        PYTHON="$REPO_ROOT/venv/bin/python"
    else
        PYTHON="python3"
    fi
fi
echo "Using interpreter for build: $PYTHON"
SMOKE_PYTHON="${SMOKE_PYTHON:-$PYTHON}"

cleanup() {
    if [[ -z "${KEEP_VENV:-}" ]]; then
        deactivate 2>/dev/null || true
        rm -rf "$SMOKE_VENV"
    else
        echo
        echo "KEEP_VENV set — leaving $SMOKE_VENV alive for inspection."
    fi
}
trap cleanup EXIT

cd "$REPO_ROOT"

if [[ -n "${FROM_INDEX:-}" && -z "${SMOKE_VERSION:-}" ]]; then
    echo "ERROR: FROM_INDEX needs SMOKE_VERSION (the published version to test)" >&2
    exit 1
fi

# 1. Build.
if [[ -z "${SKIP_BUILD:-}" && -z "${FROM_INDEX:-}" ]]; then
    echo "=== [1/6] building wheel + sdist ==="
    rm -rf dist build *.egg-info
    "$PYTHON" -m build >/dev/null
    echo "  built:"
    ls -lh dist/
fi

if [[ -z "${FROM_INDEX:-}" ]]; then
    WHEEL="$(ls -1t dist/fractal_defi-*.whl | head -1)"
    if [[ ! -f "$WHEEL" ]]; then
        echo "ERROR: no wheel found under dist/" >&2
        exit 1
    fi
    echo
    echo "Using wheel: $WHEEL"
else
    echo
    echo "Using fractal-defi==$SMOKE_VERSION from $FROM_INDEX"
fi

# 2-3. Fresh venv + install wheel.
echo
echo "=== [2/6] creating throwaway venv at $SMOKE_VENV ==="
"$SMOKE_PYTHON" -m venv "$SMOKE_VENV"
# shellcheck disable=SC1091
source "$SMOKE_VENV/bin/activate"
pip install --upgrade pip --quiet

echo
echo "=== [3/6] installing the package + test deps into smoke venv ==="
if [[ -z "${FROM_INDEX:-}" ]]; then
    pip install --quiet "$WHEEL"
else
    pip install --quiet --no-cache-dir --no-deps --index-url "$FROM_INDEX" "fractal-defi==$SMOKE_VERSION"
    python -c 'from importlib.metadata import requires; print("\n".join(r for r in requires("fractal-defi") if "extra ==" not in r))' \
        > "$SMOKE_VENV/requirements.txt"
    pip install --quiet -r "$SMOKE_VENV/requirements.txt"
fi
pip check
pip install --quiet "pytest>=8.2.2" "pytest-timeout>=2.3.0"
echo "  installed packages:"
# ``grep`` instead of ``| head -3`` — head closes the pipe after N lines
# which makes ``pip`` raise ``BrokenPipeError`` under ``set -o pipefail``.
pip show fractal-defi | grep -E '^(Name|Version|Summary):' || true
# ``-I`` from inside the venv: neither the cwd nor PYTHONPATH can put the
# repo's own ``fractal/`` ahead of the installed copy.
(cd "$SMOKE_VENV" && python -I -c '
import sys, fractal
if "site-packages" not in fractal.__file__:
    sys.exit(f"ERROR: fractal imported from {fractal.__file__}, not the installed package")
print(f"  fractal imported from {fractal.__file__}")')

# Steps 4-6 run inside the SMOKE venv after ``activate`` puts its
# ``bin/`` first on PATH. Use ``python`` (no version suffix) so it
# resolves to that venv, not the dev venv we used for the build.

# 4. Imports smoke.
echo
echo "=== [4/6] public-API imports ==="
python "$REPO_ROOT/scripts/smoke/imports.py"

# 5. Runtime smoke.
echo
echo "=== [5/6] runtime smoke (closed-form lending) ==="
python "$REPO_ROOT/scripts/smoke/runtime.py"

# 6. Full core test suite — but force pytest to resolve ``import
#    fractal`` against the WHEEL-installed copy, not the editable
#    repo. We do this by temporarily disabling ``pythonpath`` from
#    pytest.ini AND moving the tests dir to a tmp location so
#    pytest's own rootdir-conftest auto-inject doesn't add the
#    repo root either.
if [[ -z "${SKIP_TESTS:-}" ]]; then
    echo
    echo "=== [6/6] pytest -m core (against the wheel) ==="
    TEST_DIR="$SMOKE_VENV/tests"
    cp -R "$REPO_ROOT/tests" "$TEST_DIR"
    cp "$REPO_ROOT/pytest.ini" "$SMOKE_VENV/"
    cd "$SMOKE_VENV"
    python -m pytest tests/ -m core -q --no-header \
        --override-ini "pythonpath=" \
        --override-ini "testpaths=tests" \
        --maxfail=10
    cd "$REPO_ROOT"
fi

echo
echo "============================================================"
echo "  ALL SMOKE CHECKS PASSED — wheel is ready for upload"
echo "============================================================"
