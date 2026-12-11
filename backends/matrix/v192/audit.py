"""V192 strict same-run, fixed-dispatch and preparation/memory audit."""
import csv
import json
import math
import statistics
import sys

HEADER = [
    "n", "profile", "route", "rep", "ns", "prep192_ns",
    "prep190_ns", "prep191_ns", "first192_ns", "selected",
    "bytes_right", "bytes_workspace", "stage",
]
SIZES = (16, 64, 128, 256)
PROFILES = 12
ROUTES = 13
REPEATS = 9
BATCH_SIZES = (1, 4, 16, 64)

def median(values):
    return statistics.median(values)

def audit(source):
    lines = csv.reader(source)
    if next(lines, None) != HEADER:
        raise ValueError("V192 CSV header mismatch")
    samples = {}
    metadata = {}
    parity = False
    for row in lines:
        if parity:
            raise ValueError("unexpected rows after final parity")
        if row == ["ALL_PARITY_PASS"]:
            parity = True
            continue
        if len(row) != len(HEADER):
            raise ValueError("invalid CSV row width")
        try:
            n, p, r, rep, ns, p192, p190, p191, first, chosen, b_bytes, w_bytes, stage = map(int, row)
        except (ValueError, TypeError) as exc:
            raise ValueError("nonintegral field") from exc
        key = (n, p, r, rep)
        want_stage = 0 if p < 4 else 1 if p < 8 else 2
        if (n not in SIZES or not 0 <= p < PROFILES or
            not 0 <= r < ROUTES or not 0 <= rep < REPEATS or
            ns <= 0 or p192 <= 0 or p190 <= 0 or p191 <= 0 or
            first <= 0 or b_bytes < 0 or w_bytes < 0 or
            (chosen not in (0, 1) if r in (0, 12) else chosen != 2) or
            stage != want_stage or key in samples):
            raise ValueError("out-of-domain, invalid or duplicate timing")
        meta = (p192, p190, p191, first, b_bytes, w_bytes, stage)
        old = metadata.setdefault((n, p), meta)
        if old != meta:
            raise ValueError("inconsistent fixture preparation or memory")
        chosen_old = samples.get((n, p, 0, 0), (None, chosen))[1]
        if r in (0, 12) and chosen_old != chosen:
            raise ValueError("inconsistent runtime dispatch")
        samples[key] = (ns, chosen)
    expected = len(SIZES) * PROFILES * ROUTES * REPEATS
    if not parity or len(samples) != expected:
        raise ValueError(f"missing timings/parity {len(samples)}/{expected}")

    profiles = []
    for n in SIZES:
        for p in range(PROFILES):
            medians = [
                median(samples[n, p, r, rep][0]
                       for rep in range(REPEATS))
                for r in range(ROUTES)
            ]
            p192, p190, p191, first, right_bytes, workspace_bytes, stage_id = metadata[n, p]
            chosen = samples[n, p, 0, 0][1]
            if any(samples[n, p, r, rep][1] != chosen
                   for r in (0, 12) for rep in range(REPEATS)):
                raise ValueError("unstable selected V192 engine")
            best_control = min(medians[1:12])
            best_external = min(medians[9:12])
            row = {
                "n": n, "profile": p,
                "stage": ("train" if p < 4 else
                          "validation" if p < 8 else "blind"),
                "selected": ("reduction" if chosen == 0 else "cached"),
                "prep192_ns": p192, "prep190_ns": p190,
                "prep191_ns": p191, "first192_ns": first,
                "actual_first_prep_plus_call_ns": p192 + first,
                "right_payload_bytes_lower_bound": right_bytes,
                "workspace_capacity_bytes": workspace_bytes,
                "median_ns": medians,
                "strongest_control_route": 1 + min(
                    range(11), key=lambda i: medians[1+i]),
            }
            for r, name in ((0, "runtime_dispatch"),
                            (12, "owning_dispatch")):
                now = medians[r]
                row[name] = {
                    "warm_strongest": best_control / now,
                    "warm_external": best_external / now,
                    "one_call_prep_plus_warm_estimate":
                        best_control / (p192 + now),
                    "batch_vs_control_warm_estimate": {
                        str(q): q*best_control / (p192 + q*now)
                        for q in BATCH_SIZES
                    },
                    "batch_vs_v190_auto_estimate": {
                        str(q): (p190 + q*medians[1]) /
                                (p192 + q*now)
                        for q in BATCH_SIZES
                    },
                    "batch_vs_v191_cached_estimate": {
                        str(q): (p191 + q*medians[2]) /
                                (p192 + q*now)
                        for q in BATCH_SIZES
                    },
                    "break_even_calls_vs_warm_control_estimate":
                        (max(1, math.ceil(p192/(best_control-now)))
                         if best_control > now else None),
                }
            profiles.append(row)
    summary = {}
    for name in ("train", "validation", "blind"):
        subset = [p for p in profiles if p["stage"] == name]
        summary[name] = {
            "profiles": len(subset),
            "selected_reduction": sum(p["selected"] == "reduction"
                                      for p in subset),
            "selected_cached": sum(p["selected"] == "cached"
                                   for p in subset),
            "median_right_payload_bytes_lower_bound": median(
                p["right_payload_bytes_lower_bound"] for p in subset),
            "median_workspace_capacity_bytes": median(
                p["workspace_capacity_bytes"] for p in subset),
        }
        for route in ("runtime_dispatch", "owning_dispatch"):
            vals = [p[route] for p in subset]
            summary[name][route] = {
                "warm_median": median(v["warm_strongest"] for v in vals),
                "warm_wins": sum(v["warm_strongest"] > 1 for v in vals),
                "external_median": median(v["warm_external"] for v in vals),
                "one_call_prep_plus_warm_median": median(
                    v["one_call_prep_plus_warm_estimate"] for v in vals),
                "one_call_prep_plus_warm_wins": sum(
                    v["one_call_prep_plus_warm_estimate"] > 1
                    for v in vals),
                "worst_warm": min(v["warm_strongest"] for v in vals),
                "batch_medians": {
                    str(q): median(
                        v["batch_vs_control_warm_estimate"][str(q)]
                        for v in vals)
                    for q in BATCH_SIZES
                },
                "vs_v190_batch_medians": {
                    str(q): median(v["batch_vs_v190_auto_estimate"][str(q)]
                                   for v in vals)
                    for q in BATCH_SIZES
                },
                "vs_v191_batch_medians": {
                    str(q): median(v["batch_vs_v191_cached_estimate"][str(q)]
                                   for v in vals)
                    for q in BATCH_SIZES
                },
            }
    return {
        "samples": len(samples),
        "profiles": profiles,
        "summary": summary,
    }

if __name__ == "__main__":
    with open(sys.argv[1], newline="") as f:
        print(json.dumps(audit(f), allow_nan=False))
