# Source this file to use the course project's general environment with this project's code:
#
#     source scripts/gen_env.sh
#
# COURSE_ROOT is the checkout of physical-ai26-course-project (default: next to this folder).

_project_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export COURSE_ROOT="$(cd "${COURSE_ROOT:-${_project_root}/../physical-ai26-course-project}" && pwd)"

if [ ! -f "${COURSE_ROOT}/.venv/bin/activate" ]; then
    echo "No general environment at ${COURSE_ROOT}/.venv. Run 'make install-gen' there first." >&2
    return 1
fi
# shellcheck disable=SC1091
source "${COURSE_ROOT}/.venv/bin/activate"

export PYTHONPATH="${_project_root}/packages/simulator/src:${_project_root}/packages/data_verification/src"
export HF_LEROBOT_HOME="${_project_root}/datasets"
cd "${_project_root}"
unset _project_root
