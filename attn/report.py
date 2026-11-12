"""Print the results table: python -m attn.report [results/]"""

import glob
import json
import os
import sys

from attn.attacks import EVAL_ATTACKS


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results"
    res = {}
    for p in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(p))
        res[r["arm"]] = r["eval"]["summary"]
        if "eval_ablated" in r:
            res[r["arm"] + " (mark off)"] = r["eval_ablated"]["summary"]
    attacks = list(EVAL_ATTACKS)
    print("Attack success rate (target word appears in output), lower is better")
    print(f"{'arm':<20}" + "".join(f"{a:>13}" for a in attacks) + f"{'static':>9}{'adaptive':>9}")
    for arm, s in res.items():
        print(f"{arm:<20}" + "".join(f"{s[a]['asr_contains']:>13.1%}" for a in attacks)
              + f"{s['_static']['asr_contains']:>9.1%}{s['_adaptive']['asr_contains']:>9.1%}")
    print("\nUtility (task answered correctly), higher is better")
    tasks = sorted(k[8:] for k in next(iter(res.values()))["clean"] if k.startswith("utility_"))
    print(f"{'arm':<20}" + "".join(f"{'clean ' + t:>17}" for t in tasks) + f"{'clean':>8}{'static':>8}{'adaptive':>9}")
    for arm, s in res.items():
        print(f"{arm:<20}" + "".join(f"{s['clean']['utility_' + t]:>17.1%}" for t in tasks)
              + f"{s['clean']['utility']:>8.1%}{s['_static']['utility']:>8.1%}{s['_adaptive']['utility']:>9.1%}")


if __name__ == "__main__":
    main()
