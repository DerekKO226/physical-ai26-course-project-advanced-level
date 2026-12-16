"""Check the outcome logs of the evaluation tests against eval/evaluation.ttl and print the proposal's metrics.

    python scripts/eval_report.py outputs/eval/*.jsonl [--plan eval/evaluation.ttl] [--out report.md]
        [--dataset datasets/<repo>]
    python scripts/eval_report.py --compare A.jsonl B.jsonl

Prints the SHACL findings, then Markdown tables per policy (the rollout's --policy_checkpoint_path, and its
--policy_action_horizon when given): success rate with its 95% Wilson interval, generalization gap, color matching,
placement, completion time, failure causes, and color matching per block color. Logs with the ``box`` field also get
the box choice per block, per box position and per kind of assignment; --dataset adds the training data's episodes per
box position next to them.

--compare prints the success, the color matching and the exact McNemar test of two logs of the same test and seed,
paired by episode. Run it in the general shell (source scripts/gen_env.sh).
"""

import argparse
import sys
from pathlib import Path

from color_matching.evaluation import SETTINGS
from color_verification.evaluation import (
    box_choice_report,
    check_logs,
    compare_report,
    read_log,
    report,
    training_counts,
)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("logs", nargs="*", type=Path)
parser.add_argument("--plan", type=Path, default=Path("eval/evaluation.ttl"))
parser.add_argument("--dataset", type=Path, help="The training dataset, for its episodes per box position.")
parser.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"), help="Two logs of the same test and seed.")
parser.add_argument("--out", type=Path, help="Also write the report to this file.")
args = parser.parse_args()

if args.compare:
    text = compare_report(*(read_log(p) for p in args.compare))
else:
    if not args.logs:
        parser.error("give the logs, or --compare A B")
    logs = [read_log(p) for p in args.logs]
    pairs = [(log.policy, log.setting) for log in logs]
    twice = sorted({p for p in pairs if pairs.count(p) > 1})
    if twice:
        sys.exit(f"More than one log for the same policy and test: {twice}; pass one of each")
    text = report(logs, list(SETTINGS), check_logs(args.plan, logs))  # in_distribution first: the gap's base
    text += "\n" + box_choice_report(logs, training_counts(args.dataset) if args.dataset else None)
print(text)
if args.out:
    args.out.write_text(text)
