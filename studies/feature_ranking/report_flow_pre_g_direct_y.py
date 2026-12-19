"""Verify the direct-Y receipts against the corresponding flow-matching folds."""
import argparse
import csv,re
from pathlib import Path
from . import compare_flow_pre_g_direct_y as exp

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    root,out=args.root,args.out
    out.mkdir(parents=True,exist_ok=True)
    log=(root/'run.log').read_text(encoding='utf-8-sig')
    sections={}
    for block in re.split(r'(?m)^START ',log)[1:]:
     tag=block.splitlines()[0].strip()
     assert tag not in sections
     sections[tag]=block
    assert len(sections)==12
    manifest=root/'results/manifest.json'
    meta=exp.base.read(manifest)
    assert exp.protocol()==meta
    stamp=exp.base.stamp(manifest)
    rows=[]
    for label,dim,case,_,_,identity in exp.cases():
     ref=meta['references'][label]
     v=Path(ref['path'])
     p=root/'results'/f'{label}-{exp.ARM}.json'
     before,new=exp.base.read(v),exp.base.read(p)
     assert before['identity']==new['identity']==identity
     assert before['c']==new['c']==meta['c']
     assert new['manifest_sha256']==stamp and new['reference']==ref['sha256']==exp.base.stamp(v)
     block=sections.pop(p.stem)
     for line in ('X pretraining complete:','C=0 step=3000/3000','C=0.021935347 step=6000/6000'):
      assert block.count(line)==1
     assert 'DONE '+p.stem+' '+str(new['warm']['truth_ranks'])+' -> '+str(new['final']['truth_ranks']) in block
     row=dict(dim=dim,**identity,reference=v.as_posix(),reference_sha256=ref['sha256'],result=p.as_posix(),
              result_sha256=exp.base.stamp(p))
     for key,r in [('flow',before),('direct',new)]:
      exp.prior.check_result(r,case['permutation'])
      point=r['points'][-1]
      scores=r['final']['scores']
      expected=[1+sum(s>q for s in scores) for q in point['score'][:2]]
      assert expected==point['ranks'][:2]
      row.update({f'{key}_x1':expected[0],f'{key}_x2':expected[1],f'{key}_hit':int(max(expected)==2),
                  f'{key}_ever':int(any(max(q['ranks'][:2])<=2 for q in r['points']))})
     rows.append(row)
    assert not sections and len(rows)==12
    with (out/'direct-y.csv').open('w',encoding='utf8',newline='') as f:
     writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
     writer.writeheader()
     writer.writerows(rows)
    for task in ('ring','xor'):
     group=[r for r in rows if r['task']==task]
     print(task,sum(r['flow_hit'] for r in group),sum(r['direct_hit'] for r in group),
           [(r['seed'],r['fold'],r['direct_x1'],r['direct_x2']) for r in group])
    print('12 direct Y ranking paths and matched old FM paths independently verified')

if __name__=='__main__':
    main()
