"""Standard-library check of the public paused-run CSVs; does not verify unshipped weights."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

root=Path(__file__).resolve().parent
manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
for name,expected in manifest['files'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
def rows(name):
    with (root/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
candidates=rows('candidates.csv');assert len(candidates)==185
groups=defaultdict(list)
for r in candidates:groups[(r['task'],r['seed'],r['fold'],r['condition'])].append(r)
chosen={}
for key,items in groups.items():
    selected=[r for r in items if r['selected']=='1']
    if len(items)==3:
        best=min(items,key=lambda r:float(r['validation_loss']))
        assert len(selected)==1 and selected[0]['c_index']==best['c_index'],key
        chosen[key]=best
    else:assert not selected,key
final=[r for r in rows('rankings.csv') if r['step']=='6000'];assert len(final)==61
for r in final:
    key=(r['task'],r['seed'],r['fold'],r['condition']);best=chosen[key]
    assert r['truth0_rank']==best['truth0_rank'] and r['truth1_rank']==best['truth1_rank'],key
    assert r['both_top2']==best['both_top2'],key
names={r['condition'] for r in final}
cases={(r['task'],r['seed'],r['fold']) for r in final}
paired={k for k in cases if {r['condition'] for r in final if (r['task'],r['seed'],r['fold'])==k}==names}
assert sum(k[0]=='ring' for k in paired)==6 and sum(k[0]=='xor' for k in paired)==1
counts={name:sum(int(r['both_top2']) for r in final if r['task']=='ring' and r['condition']==name) for name in names}
assert counts==dict(flow_real=5,flow_replay=4,flow_raw4=2,flow_raw16=1,flow_ssl4=5,flow_ssl16=5,ce_real=2,ce_fix16=3)
print(json.dumps(dict(status='verified_partial',candidates=185,selected_conditions=61,
    ring_complete_folds=6,xor_complete_folds=1,ring_hits=counts),ensure_ascii=False))
