"""V189 strict same-run prepared-right performance and provenance audit."""
import csv
import json
import math
import statistics
import sys

HEADER = ["n", "profile", "route", "rep", "ns", "prep_ns", "stage"]
SIZES = (16, 64, 128, 256)
PROFILES = 9
ROUTES = 9
REPEATS = 9

def audit(stream):
    rows = csv.reader(stream)
    if next(rows, None) != HEADER:
        raise ValueError("CSV header")
    samples = {}
    preparations = {}
    marker = False
    for row in rows:
        if marker:
            raise ValueError("rows after parity marker")
        if row == ["ALL_PARITY_PASS"]:
            marker = True
            continue
        if len(row) != len(HEADER):
            raise ValueError("row width")
        try:
            n, p, route, rep, ns, prep_ns, stage = map(int, row)
        except (TypeError, ValueError) as exc:
            raise ValueError("non-integral timestamp or field") from exc
        key = (n, p, route, rep)
        expected_stage = 0 if p < 3 else 1 if p < 6 else 2
        if (n not in SIZES or not 0 <= p < PROFILES
                or not 0 <= route < ROUTES or not 0 <= rep < REPEATS
                or ns <= 0 or prep_ns <= 0 or stage != expected_stage
                or key in samples):
            raise ValueError("invalid, duplicate or out-of-domain sample")
        prior = preparations.setdefault((n, p), prep_ns)
        if prior != prep_ns:
            raise ValueError("inconsistent preparation sample")
        samples[key] = ns
    expected = len(SIZES) * PROFILES * ROUTES * REPEATS
    if not marker or len(samples) != expected:
        raise ValueError("missing samples or absent parity marker")
    profiles = []
    for n in SIZES:
        for p in range(PROFILES):
            med = [
                statistics.median(samples[n, p, r, i] for i in range(REPEATS))
                for r in range(ROUTES)
            ]
            prep_ns = preparations[n, p]
            best_control = min(med[2:])
            best_external = min(med[6:])
            prepared_ns = min(med[0], med[1])
            gain = best_control - prepared_ns
            break_even = max(1, math.ceil(prep_ns / gain)) if gain > 0 else None
            profiles.append({
                "n": n, "profile": p,
                "stage": ("train" if p < 3 else "validation" if p < 6 else "blind"),
                "prep_ns": prep_ns, "median_ns": med,
                "prepared_warm_vs_strongest": best_control / prepared_ns,
                "prepared_cold_vs_strongest": best_control / (prepared_ns + prep_ns),
                "prepared_warm_vs_external": best_external / prepared_ns,
                "workspace_vs_strongest": best_control / med[1],
                "break_even_calls": break_even,
                "winning_prepared_route": 0 if med[0] <= med[1] else 1
            })
    summary = {}
    for stage in ("train", "validation", "blind"):
        subset = [p for p in profiles if p["stage"] == stage]
        summary[stage] = {
            "profiles": len(subset),
            "warm_vs_strongest_median": statistics.median(
                p["prepared_warm_vs_strongest"] for p in subset),
            "cold_vs_strongest_median": statistics.median(
                p["prepared_cold_vs_strongest"] for p in subset),
            "warm_vs_external_median": statistics.median(
                p["prepared_warm_vs_external"] for p in subset),
            "wins_strongest_warm": sum(
                p["prepared_warm_vs_strongest"] > 1 for p in subset),
            "wins_strongest_cold": sum(
                p["prepared_cold_vs_strongest"] > 1 for p in subset),
            "measurable_break_even": sum(
                p["break_even_calls"] is not None for p in subset),
        }
    return {"samples": len(samples), "profiles": profiles, "summary": summary}

if __name__ == "__main__":
    with open(sys.argv[1], newline="") as f:
        print(json.dumps(audit(f), allow_nan=False))
