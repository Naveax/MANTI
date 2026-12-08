import csv
from collections import defaultdict
from pathlib import Path
root=Path(__file__).parent
g=defaultdict(list)
with (root/'train.csv').open() as f:
    for r in csv.DictReader(f):g[int(r['bits']),int(r['div'])].append((float(r['packed_ns']),int(r['width'])))
with (root/'selected.txt').open('w') as f:
    for (b,d),rows in sorted(g.items()):
        m=min(t for t,w in rows);w=min(w for t,w in rows if t<=m*1.03)
        f.write(f'{b} {w} {d}\n')
