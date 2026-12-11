"""Strict V191 independent paired-cache runtime audit, including batch amortization."""
import csv
import json
import math
import statistics
import sys

HEADER = ["n", "profile", "route", "rep", "ns",
          "prep191_ns", "prep190_ns", "used_cache", "stage"]
SIZES = (16, 64, 128, 256)
PROFILES = 12
ROUTES = 14
REPEATS = 9
RUNS = (1, 4, 16, 64)

def median(values):
    return statistics.median(values)

def audit(stream):
    rows = csv.reader(stream)
    if next(rows, None) != HEADER:
        raise ValueError("V191 CSV header")
    samples = {}
    prep = {}
    marker = False
    for row in rows:
        if marker:
            raise ValueError("rows after parity marker")
        if row == ["ALL_PARITY_PASS"]:
            marker = True
            continue
        if len(row) != len(HEADER):
            raise ValueError("CSV row width")
        try:
            n, p, r, rep, ns, p191, p190, cached, stage = map(int, row)
        except (TypeError, ValueError) as exc:
            raise ValueError("non-integer V191 measurement") from exc
        key = (n, p, r, rep)
        expected_stage = 0 if p < 4 else 1 if p < 8 else 2
        if (n not in SIZES or not 0 <= p < PROFILES or
                not 0 <= r < ROUTES or not 0 <= rep < REPEATS or
                ns <= 0 or p191 <= 0 or p190 <= 0 or
                stage != expected_stage or key in samples or
                ((r in (0, 1) and cached not in (0, 1)) or
                 (r == 2 and cached != 0) or
                 (r > 2 and cached != 2))):
            raise ValueError("invalid or duplicate sample / metadata")
        original = prep.setdefault((n, p), (p191, p190))
        if original != (p191, p190):
            raise ValueError("inconsistent preparation timing for one fixture")
        samples[key] = (ns, cached)
    expected = len(SIZES) * PROFILES * ROUTES * REPEATS
    if not marker or len(samples) != expected:
        raise ValueError(f"measurement coverage {len(samples)}/{expected}")
    profiles = []
    for n in SIZES:
        for p in range(PROFILES):
            med = [
                median(samples[n, p, r, rep][0]
                       for rep in range(REPEATS))
                for r in range(ROUTES)
            ]
            p191, p190 = prep[n, p]
            control = min(med[3:])
            external = min(med[11:])
            cache_hits = sum(samples[n, p, 0, rep][1]
                             for rep in range(REPEATS))
            if cache_hits not in (0, REPEATS):
                raise ValueError("unstable fixed-B cache availability")
            row = {
                "n": n, "profile": p,
                "stage": ("train" if p < 4 else
                          "validation" if p < 8 else "blind"),
                "prep191_ns": p191, "prep190_ns": p190,
                "cache_hits": cache_hits,
                "medians_ns": med,
                "best_control": 3+min(range(ROUTES-3),
                                      key=lambda x: med[3+x]),
            }
            for r, name in ((0, "cached_workspace"),
                            (1, "owning"),
                            (2, "no_avx2")):
                ns = med[r]
                saving = control-ns
                row[name] = {
                    "warm_strongest": control/ns,
                    "warm_external": external/ns,
                    "prep_plus_warm_estimate": control/(ns+p191),
                    "batch_ratio": {
                        str(count): (count*control)/(p191+count*ns)
                        for count in RUNS
                    },
                    "break_even_calls_estimate": (
                        max(1, math.ceil(p191/saving))
                        if saving > 0 else None
                    ),
                }
            row["v190_auto"] = {
                "warm_strongest": control/med[3],
                "prep_plus_warm_estimate": control/(med[3]+p190),
                "batch_ratio": {
                    str(count): (count*control)/(p190+count*med[3])
                    for count in RUNS
                },
            }
            profiles.append(row)
    summary = {}
    for stage in ("train", "validation", "blind"):
        subset = [x for x in profiles if x["stage"] == stage]
        summary[stage] = {
            "profiles": len(subset),
            "cache_eligible": sum(x["cache_hits"] == REPEATS
                                  for x in subset),
        }
        for name in ("cached_workspace", "owning", "no_avx2",
                     "v190_auto"):
            vals = [x[name] for x in subset]
            summary[stage][name] = {
                "warm_median": median(v["warm_strongest"]
                                      for v in vals),
                "warm_wins": sum(v["warm_strongest"] > 1 for v in vals),
                "prep_plus_warm_median": median(
                    v["prep_plus_warm_estimate"] for v in vals),
                "prep_plus_warm_wins": sum(
                    v["prep_plus_warm_estimate"] > 1 for v in vals),
                "batch_median": {
                    str(count): median(v["batch_ratio"][str(count)]
                                       for v in vals)
                    for count in RUNS
                },
            }
            if name != "v190_auto":
                summary[stage][name]["external_median"] = median(
                    v["warm_external"] for v in vals)
                summary[stage][name]["worst_warm"] = min(
                    v["warm_strongest"] for v in vals)
    return {
        "samples": len(samples),
        "profiles": profiles,
        "summary": summary,
    }

if __name__ == "__main__":
    with open(sys.argv[1], newline="") as file:
        print(json.dumps(audit(file), allow_nan=False))
