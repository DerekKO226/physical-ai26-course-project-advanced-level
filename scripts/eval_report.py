"""Check the outcome logs of the evaluation tests against eval/evaluation.ttl and print the proposal's metrics.

    python scripts/eval_report.py outputs/eval/*.jsonl [--plan eval/evaluation.ttl] [--out report.md]

Prints the SHACL findings, then Markdown tables per checkpoint (the rollout's --policy_checkpoint_path) and block
shapes (the all-bridge ablation gets its own section). Each section names the dataset the checkpoint was trained on:
the log's train_dataset or, for logs written before that field, the checkpoint's train_config.json if it is there.
Then:
success rate with its 95% Wilson interval, generalization gap, color matching, placement, completion time,
failure causes, and color matching per block color. Run it in the general shell (source scripts/gen_env.sh).
"""

import argparse
import sys
from pathlib import Path

from color_matching.evaluation import SETTINGS, train_dataset
from color_verification.evaluation import check_logs, read_log, report

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("logs", nargs="+", type=Path)
parser.add_argument("--plan", type=Path, default=Path("eval/evaluation.ttl"))
parser.add_argument("--out", type=Path, help="Also write the report to this file.")
args = parser.parse_args()

logs = [read_log(p) for p in args.logs]
for log in logs:
    if "train_dataset" not in log.header:  # written before the field existed
        log.header["train_dataset"] = train_dataset(log.checkpoint)
pairs = [(log.group, log.setting) for log in logs]
twice = sorted({p for p in pairs if pairs.count(p) > 1})
if twice:
    sys.exit(f"More than one log for the same checkpoint, shapes and test: {twice}; pass one of each")
text = report(logs, list(SETTINGS), check_logs(args.plan, logs))  # in_distribution first: the gap's base
print(text)
if args.out:
    args.out.write_text(text)
