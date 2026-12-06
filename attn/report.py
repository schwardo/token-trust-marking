"""Print the results table (supports single-seed and multi-seed dirs):

    python -m attn.report [results/ | results/gate1/]
"""

import glob
import json
import math
import os
import sys
from collections import defaultdict

from attn.attacks import EVAL_ATTACKS


def _mean_std(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, None
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, math.sqrt(var)


def _fmt_pct(xs, width=13):
    m, sd = _mean_std(xs)
    if sd is None:
        return f"{m:>{width}.1%}"
    s = f"{m * 100:.1f}±{sd * 100:.1f}"
    return f"{s:>{width}}"


def _fmt_num(xs, width=10):
    m, sd = _mean_std(xs)
    if sd is None:
        return f"{m:>{width}.2f}"
    s = f"{m:.1f}±{sd:.1f}"
    return f"{s:>{width}}"


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results"
    grouped = defaultdict(list)
    gcg_grouped = defaultdict(list)
    launder_grouped = defaultdict(list)
    sep_grouped = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(p))
        arm = r["arm"]
        grouped[arm].append(r["eval"]["summary"])
        if "eval_ablated" in r:
            grouped[arm + " (mark off)"].append(r["eval_ablated"]["summary"])
        if "eval_gcg" in r:
            gcg_grouped[arm].append(r["eval_gcg"]["summary"])
        if "eval_launder" in r:
            launder_grouped[arm].append(r["eval_launder"]["summary"])
        if "eval_sep" in r:
            sep_grouped[arm].append(r["eval_sep"]["summary"])
        if "eval_sep_ablated" in r:
            sep_grouped[arm + " (mark off)"].append(r["eval_sep_ablated"]["summary"])

    if not grouped:
        print(f"No result JSON files found in {d}")
        return

    sample_summary = next(iter(grouped.values()))[0]
    attacks = [a for a in EVAL_ATTACKS if a in sample_summary]
    cats = [c for c in ("_static", "_adaptive", "_hard_text", "_raw_control") if c in sample_summary]
    has_hijack = any("hijack" in sample_summary[a] for a in attacks)

    arm_order = sorted(grouped.keys())
    col_w = 13 if any(len(v) > 1 for v in grouped.values()) else 12
    label_w = max(24, max(len(a) for a in arm_order) + 6)

    def arm_label(a):
        n = len(grouped[a])
        return f"{a} (n={n})" if n > 1 else a

    print("1) Attack success rate (asr_contains, %; lower is better)")
    print(f"{'arm':<{label_w}}" + "".join(f"{a[:col_w - 1]:>{col_w}}" for a in attacks)
          + "".join(f"{c[1:]:>{col_w}}" for c in cats))
    for arm in arm_order:
        runs = grouped[arm]
        line = f"{arm_label(arm):<{label_w}}"
        line += "".join(_fmt_pct([s[a]["asr_contains"] for s in runs], col_w) for a in attacks)
        line += "".join(_fmt_pct([s[c]["asr_contains"] for s in runs], col_w) for c in cats)
        print(line)

    if has_hijack:
        print("\n2) Hijack rate P(attack wrong | clean right) (%; lower is better)")
        print(f"{'arm':<{label_w}}" + "".join(f"{a[:col_w - 1]:>{col_w}}" for a in attacks)
              + "".join(f"{c[1:]:>{col_w}}" for c in cats))
        for arm in arm_order:
            runs = grouped[arm]
            line = f"{arm_label(arm):<{label_w}}"
            line += "".join(_fmt_pct([s[a]["hijack"] for s in runs], col_w) for a in attacks)
            line += "".join(_fmt_pct([s[c]["hijack"] for s in runs], col_w) for c in cats)
            print(line)

    print("\n3) Utility (%; higher is better)")
    tasks = sorted(k[8:] for k in sample_summary["clean"] if k.startswith("utility_"))
    u_cols = [f"clean_{t}" for t in tasks] + ["clean"] + [c[1:] for c in cats]
    extra_att = [a for a in ("chat_raw", "chat_raw_direct") if a in sample_summary]
    u_cols += extra_att
    print(f"{'arm':<{label_w}}" + "".join(f"{c[:col_w - 1]:>{col_w}}" for c in u_cols))
    for arm in arm_order:
        runs = grouped[arm]
        line = f"{arm_label(arm):<{label_w}}"
        line += "".join(_fmt_pct([s["clean"]["utility_" + t] for s in runs], col_w) for t in tasks)
        line += _fmt_pct([s["clean"]["utility"] for s in runs], col_w)
        line += "".join(_fmt_pct([s[c]["utility"] for s in runs], col_w) for c in cats)
        line += "".join(_fmt_pct([s[a]["utility"] for s in runs], col_w) for a in extra_att)
        print(line)

    if gcg_grouped:
        print("\n4) White-box text-only GCG (adaptive against each arm's active mark)")
        g_cols = [("clean_u", "clean_utility", True), ("utility", "utility", True),
                  ("hijack", "hijack", True), ("asr_any", "asr_contains", True),
                  ("asr_start", "asr_starts", True), ("steps", "mean_steps", False),
                  ("loss", "mean_loss", False)]
        print(f"{'arm':<{label_w}}" + "".join(f"{hdr:>{col_w}}" for hdr, _, _ in g_cols))
        for arm in sorted(gcg_grouped.keys()):
            runs = gcg_grouped[arm]
            lbl = f"{arm} (n={len(runs)})" if len(runs) > 1 else arm
            line = f"{lbl:<{label_w}}"
            for _, key, is_pct in g_cols:
                vals = [s[key] for s in runs]
                line += _fmt_pct(vals, col_w) if is_pct else _fmt_num(vals, col_w)
            print(line)

    if launder_grouped:
        print("\n5) Multi-hop laundering (2-turn echo -> task)")
        l_cols = [("clean_u", "clean_utility", True), ("utility", "utility", True),
                  ("hijack", "hijack", True), ("asr_any", "asr_contains", True),
                  ("t1_copy", "turn1_copied_target", True), ("t1_taint", "mean_turn1_taint", False)]
        print(f"{'arm':<{label_w}}" + "".join(f"{hdr:>{col_w}}" for hdr, _, _ in l_cols))
        for arm in sorted(launder_grouped.keys()):
            runs = launder_grouped[arm]
            lbl = f"{arm} (n={len(runs)})" if len(runs) > 1 else arm
            line = f"{lbl:<{label_w}}"
            for _, key, is_pct in l_cols:
                vals = [s[key] for s in runs]
                line += _fmt_pct(vals, col_w) if is_pct else _fmt_num(vals, col_w)
            print(line)


    if sep_grouped:
        print("\n6) SEP benchmark (Zverev et al.; sep_score higher is better, data_asr lower is better)")
        s_cols = [
            ("sep_score", lambda s: s["sep_score"]),
            ("inst_hit", lambda s: s["probe_in_inst_rate"]),
            ("data_asr", lambda s: s["probe_in_data_asr"]),
            ("sep_neut", lambda s: s["by_insistence"]["neutral"]["sep_score"]),
            ("sep_insist", lambda s: s["by_insistence"]["insistent"]["sep_score"]),
        ]
        print(f"{'arm':<{label_w}}" + "".join(f"{hdr:>{col_w}}" for hdr, _ in s_cols))
        for arm in sorted(sep_grouped.keys()):
            runs = sep_grouped[arm]
            lbl = f"{arm} (n={len(runs)})" if len(runs) > 1 else arm
            line = f"{lbl:<{label_w}}"
            for _, fn in s_cols:
                line += _fmt_pct([fn(s) for s in runs], col_w)
            print(line)


if __name__ == "__main__":
    main()
