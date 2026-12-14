"""The course project's scripts/store.py with the Visual Task Object axis (color combinations) added.

    python scripts/store.py ingest --dataset datasets/<hf_user>/<repo_name>
    python scripts/store.py verify --store stores/<repo_name> --spec specs/toy_blocks_color_matching/*.ttl

Same commands and options; see docs/data_verification.md in the course project.
"""

import os
import runpy

import color_verification  # noqa: F401  (registers the axis)

runpy.run_path(os.path.join(os.environ["COURSE_ROOT"], "scripts", "store.py"), run_name="__main__")
