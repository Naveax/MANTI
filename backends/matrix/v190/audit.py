"""Strict V190 end-to-end exact benchmark audit; no retrospective dispatcher claims."""
import csv
import json
import math
import statistics
import sys

HEADER = ["n", "profile", "route", "rep", "ns", "prep190_ns",
          "prep189_ns", "selected", "stage"]
SIZES = (16, 64, 128, 256)
ROUTES = 13
PROFILES = 12
REPEATS = 9

def median(values):
    return statistics.median(values)

def audit(stream):
    reader = csv.reader(stream)
    if next(reader, None) != HEADER:
        raise ValueError("V190 header mismatch")
    samples = {}
    prep = {}
    marker = False
    for row in reader:
        if marker:
            raise ValueError("trailing entries after parity marker")
        if row == ["ALL_PARITY_PASS"]:
            marker = True
            continue
        if len(row) != len(HEADER):
            raise ValueError("wrong CSV row width")
        try:
            n, profile, route, rep, ns, p190, p189, selected, stage = map(int, row)
        except (ValueError, TypeError) as e:
            raise ValueError("non-integral timing or metadata") from e
        key = (n, profile, route, rep)
        expected_stage = 0 if profile < 4 else 1 if profile < 8 else 2
        if (n not in SIZES or not 0 <= profile < PROFILES or
            not 0 <= route < ROUTES or not 0 <= rep < REPEATS or
            ns <= 0 or p190 <= 0 or p189 <= 0 or stage != expected_stage or
            key in samples or (selected not in (0, 1) if route == 2
                               else selected != 2)):
            raise ValueError("missing, invalid, extra or duplicate measurement")
        old = prep.setdefault((n, profile), (p190, p189))
        if old != (p190, p189):
            raise ValueError("inconsistent preparation timestamps")
        samples[key] = (ns, selected)
    expected = len(SIZES) * PROFILES * ROUTES * REPEATS
    if not marker or len(samples) != expected:
        raise ValueError(f"coverage {len(samples)}/{expected}, marker={marker}")

    profiles = []
    for n in SIZES:
        for p in range(PROFILES):
            times = [median(samples[n, p, route, rep][0]
                            for rep in range(REPEATS))
                     for route in range(ROUTES)]
            decisions = {
                "scalar": sum(samples[n, p, 2, rep][1] == 0
                              for rep in range(REPEATS)),
                "owning": sum(samples[n, p, 2, rep][1] == 1
                              for rep in range(REPEATS)),
            }
            if sum(decisions.values()) != REPEATS:
                raise ValueError("auto routing accounting")
            best_control = min(times[3:])
            best_external = min(times[10:])
            p190, p189 = prep[n, p]
            row = {
                "n": n, "profile": p,
                "stage": ("train" if p < 4 else
                          "validation" if p < 8 else "blind"),
                "median_ns": times, "prep190_ns": p190, "prep189_ns": p189,
                "selected": decisions,
                "best_control_route": 3 + min(range(10), key=lambda i: times[3+i]),
            }
            for route, name in ((0, "owning"), (1, "workspace"),
                                (2, "auto")):
                warm = times[route]
                delta = best_control - warm
                row[name] = {
                    "warm_vs_strongest": best_control / warm,
                    "warm_vs_external": best_external / warm,
                    # This is an amortization estimate, NOT a separately
                    # timed cold first call. The warm median is used once.
                    "prep_plus_warm_estimate_vs_strongest":
                        best_control / (p190 + warm),
                    "break_even_calls_estimate":
                        max(1, math.ceil(p190 / delta)) if delta > 0 else None,
                }
            profiles.append(row)
    summary = {}
    for stage in ("train", "validation", "blind"):
        subset = [x for x in profiles if x["stage"] == stage]
        summary[stage] = {"profiles": len(subset)}
        for route in ("owning", "workspace", "auto"):
            vals = [x[route] for x in subset]
            summary[stage][route] = {
                "warm_strongest_median": median(
                    x["warm_vs_strongest"] for x in vals),
                "warm_external_median": median(
                    x["warm_vs_external"] for x in vals),
                "prep_plus_warm_strongest_median": median(
                    x["prep_plus_warm_estimate_vs_strongest"] for x in vals),
                "warm_wins_strongest": sum(
                    x["warm_vs_strongest"] > 1 for x in vals),
                "prep_plus_warm_wins": sum(
                    x["prep_plus_warm_estimate_vs_strongest"] > 1
                    for x in vals),
                "worst_warm": min(x["warm_vs_strongest"] for x in vals),
                "best_warm": max(x["warm_vs_strongest"] for x in vals),
            }
    return {"samples": len(samples), "profiles": profiles, "summary": summary}

if __name__ == "__main__":
    with open(sys.argv[1], newline="") as f:
        print(json.dumps(audit(f), allow_nan=False))
