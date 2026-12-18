"""Classical, generative classifier control, using only the standard sklearn selector."""
import sys
import time
from pathlib import Path

if sys.argv[1]=='rf':
    import optree
import generative_bench as b
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectFromModel
import numpy as np

OUT=b.ROOT/'results/studies/fm_discriminant_20261216'
PLAN=b.ROOT/'docs/plans/PLAN_20261216_GENERATIVE_LDA.md'
SOURCES=[Path(__file__),Path(b.__file__),PLAN,b.ROOT/'Feature-Selection-Benchmark/src/data.py']


def design():
    freezes={suite:b.OUT/suite/'freeze.json' for suite in ('syn','rf','noise')}
    sources={str(x.relative_to(b.ROOT)):b.hash_file(x) for x in SOURCES+list(freezes.values())}
    for suite,p in freezes.items():
        frozen=b.read(p)
        assert len(frozen['inputs'])==dict(syn=120,rf=11,noise=13)[suite]
        assert frozen['config']['source'][str(Path(b.__file__).relative_to(b.ROOT))] == b.hash_file(Path(b.__file__))
    return dict(paper=b.REV,source=sources,selector='SelectFromModel(LinearDiscriminantAnalysis(), threshold=-np.inf, max_features=K)',
                limit=7200)


def run(suite):
    lock=OUT/'design.json'
    assert b.read(lock)==design()
    data=b.read(b.OUT/suite/'freeze.json')
    assert b.sklearn.__version__==data['config']['sklearn'] and np.__version__==data['config']['numpy']
    assert b.reference()==data['config']['source']
    folder=OUT/'raw'
    folder.mkdir(exist_ok=True)
    start=time.time()
    b.save(OUT/(suite+'.start.json'),dict(start=start,freeze=b.hash_file(lock)))
    count=0
    for name,x,y,k,info,other in dict(syn=b.synthetic,rf=b.rf,noise=b.noise)[suite]():
        ref=data['inputs'][name]
        assert ref['x']==b.real.digest(x) and ref['k']==k and all(ref[key]==value for key,value in info.items())
        y=np.asarray(y,dtype=np.int64).ravel()
        assert ref['y']==b.real.digest(y)
        before=time.time()
        assert before-start<7200
        b.save(folder/(name+'.start'),dict(start=before))
        estimator=SelectFromModel(LinearDiscriminantAnalysis(),threshold=-np.inf,max_features=k)
        estimator.fit(x,y)
        idx=estimator.get_support(indices=True)
        assert idx.shape==(k,) and (np.diff(idx)>0).all()
        scores=np.linalg.norm(estimator.estimator_.coef_,axis=0,ord=estimator.norm_order)
        assert np.isfinite(scores).all()
        np.testing.assert_array_equal(idx,np.sort(np.argsort(-scores,kind='stable')[:k]))
        selection=folder/(name+'.npz')
        with selection.open('xb') as stream:
            np.savez_compressed(stream,idx=idx,scores=scores)
        del estimator
        meta=dict(name=name,sha=b.hash_file(selection),selector_seconds=time.time()-before)
        if suite!='syn':
            stats,preds=b.evaluate(suite,info,x,y,other,idx)
            predfile=folder/(name+'-pred.npz')
            with predfile.open('xb') as stream:
                np.savez_compressed(stream,**preds)
            meta.update(metrics=stats,pred=b.hash_file(predfile))
        b.save(folder/(name+'.json'),meta)
        count+=1
        if suite!='syn' or count%24==0:
            print(suite,count,name,round(time.time()-start),flush=True)
    assert count==len(data['inputs']) and time.time()-start<7200
    b.save(OUT/(suite+'.done.json'),dict(end=time.time(),count=count))


if __name__=='__main__':
    if b.MODE=='freeze':
        fixed=design()
        OUT.mkdir(exist_ok=False)
        b.save(OUT/'design.json',fixed)
        print('Frozen',b.hash_file(OUT/'design.json'))
    else:
        run(b.MODE)
