import json
from testbench import graph,P
from policy32 import key
j=json.loads((P/'bench_results.json').read_text());a=json.loads((P/'end_results_400.json').read_text());b=json.loads((P/'end_results_500.json').read_text());pol={}
for r,x,y in zip(j['profiles'],a['profiles'],b['profiles']):
 nodes,_,_=graph(r['profile'],320);base=r['train_ref'];c=r['candidate'];pol[key(nodes)]={'resident':c if r['accepted'] and min(x['update_speedup'],y['update_speedup'])>=1.05 else base,'materialized':c if r['accepted'] and min(x['full_speedup'],y['full_speedup'])>=1.05 else base}
(P/'public_policy.json').write_text(json.dumps(pol,indent=2))
