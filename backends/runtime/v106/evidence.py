"""Fail-closed audit of V106 blind benchmark output (one compiler/run)."""
import argparse
import csv
import json
import math
from pathlib import Path

PROFILES = {f'math_{k}_{m}': 4096 for k in range(3) for m in range(3)}
PROFILES.update({f'geometry_{p}': 16384 for p in ('small', 'mixed', 'full', 'degenerate')})
PROFILES.update({f'physics_{s}': 4096 for s in (1, 4, 16, 32, 128)})
FAMILIES = ('classic', 'manti')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(s):
    x = float(s)
    require(math.isfinite(x) and x >= 0, 'invalid timing')
    return x


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-8)


def audit(lines):
    decisions, blind, raw, ratios = {}, {}, {}, {}
    markers = 0
    for row in csv.reader(lines):
        if not row:
            continue
        tag = row[0]
        if tag == 'ALL_PARITY_PASS':
            require(len(row) == 1, 'invalid parity marker')
            markers += 1
            continue
        require(tag in ('DECISION', 'BLIND', 'RAW', 'RATIO'), 'unexpected record: ' + tag)
        require(len(row) == {'DECISION': 9, 'BLIND': 9, 'RAW': 6, 'RATIO': 5}[tag], 'record length')
        profile = row[1]
        require(profile in PROFILES and int(row[2]) == PROFILES[profile], 'profile/size mismatch')
        if tag == 'RATIO':
            require(profile not in ratios, 'duplicate ratio')
            ratios[profile] = (number(row[3]), number(row[4]))
            continue
        family = row[3]
        require(family in FAMILIES, 'unknown family')
        key = (profile, family)
        if tag == 'DECISION':
            require(key not in decisions and row[4] and row[5], 'duplicate/empty decision')
            require(row[6] in ('0', '1'), 'invalid acceptance')
            accepted = row[6] == '1'
            require(not accepted or row[4] == row[5], 'accepted route differs from winner')
            require(int(row[8]) == 100000, 'unexpected amortization horizon')
            decisions[key] = (row[4], row[5], accepted, number(row[7]))
        elif tag == 'BLIND':
            require(key not in blind and row[4], 'duplicate/empty blind result')
            require(int(row[8]) == 36, 'sample count')
            blind[key] = (row[4], number(row[5]), number(row[6]), number(row[7]))
        else:
            idx = int(row[4])
            bucket = raw.setdefault(key, {})
            require(0 <= idx < 36 and idx not in bucket, 'duplicate/invalid sample')
            bucket[idx] = number(row[5])
    keys = {(p, f) for p in PROFILES for f in FAMILIES}
    require(markers == 1, 'missing/duplicate parity marker')
    require(set(decisions) == set(blind) == set(raw) == keys, 'incomplete profiles')
    require(set(ratios) == set(PROFILES), 'incomplete ratios')
    result = []
    for p in PROFILES:
        record = {'profile': p, 'n': PROFILES[p]}
        for f in FAMILIES:
            key = (p, f)
            winner, selected, accepted, calibration = decisions[key]
            route, cold, median, p95 = blind[key]
            require(route == selected, 'blind route differs from selected')
            require(set(raw[key]) == set(range(36)), 'missing samples')
            ordered = sorted(raw[key].values())
            require(median > 0 and p95 > 0 and close(median, ordered[17]) and close(p95, ordered[34]), 'summary mismatch')
            record[f] = dict(winner=winner, selected=selected, accepted=accepted, calibration_ms=calibration, cold_ns=cold, median_ns=median, p95_ns=p95)
        a, b = record['classic'], record['manti']
        ratio = a['median_ns'] / b['median_ns']
        tail = a['p95_ns'] / b['p95_ns']
        require(close(ratio, ratios[p][0]) and close(tail, ratios[p][1]), 'ratio mismatch')
        record.update(median_speedup=ratio, p95_speedup=tail)
        record['projected_speedup_including_calibration'] = {
            str(n): (a['calibration_ms'] * 1e6 + a['cold_ns'] + (n - 1) * a['median_ns']) /
                    (b['calibration_ms'] * 1e6 + b['cold_ns'] + (n - 1) * b['median_ns'])
            for n in (1, 10, 100, 1000, 100000)
            if b['calibration_ms'] * 1e6 + b['cold_ns'] + (n - 1) * b['median_ns'] > 0
        }
        result.append(record)
    return {'profiles': len(result), 'raw_samples': len(keys) * 36,
            'at_least_10x': sum(r['median_speedup'] >= 10 for r in result), 'results': result}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv', type=Path)
    args = ap.parse_args()
    with args.csv.open(newline='', encoding='utf-8') as source:
        print(json.dumps(audit(source), indent=2, allow_nan=False))
