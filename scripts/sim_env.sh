# Source this file to use the course project's simulator environment with this project's code:
#
#     source scripts/sim_env.sh
#
# COURSE_ROOT is the checkout of physical-ai26-course-project (default: next to this folder).

_project_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export COURSE_ROOT="$(cd "${COURSE_ROOT:-${_project_root}/../physical-ai26-course-project}" && pwd)"

# shellcheck disable=SC1091
source "${COURSE_ROOT}/scripts/sim_env.sh" || return 1

export PYTHONPATH="${_project_root}/packages/simulator/src"
export HF_LEROBOT_HOME="${_project_root}/datasets"
cd "${_project_root}"
unset _project_root
