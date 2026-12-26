"""Offline matched comparison, preserving the 70-label reference and unbalanced Folds."""
import argparse
import csv
import json
from pathlib import Path

import torch
import numpy as np

from . import few_noise_ssl as f
from .prepare_few_noise_ssl import partition
from .report_consistency_two_columns import count_row
from .report_softmatch_two_columns import near
from .report_ssl_two_columns import require

s = f.s
METHODS = f.ARMS
NAMES = ('普通监督','FixMatch','SM .999','SM .99','VAT','MT 学生','MT 教师')
REFERENCE = s.ROOT/'docs/记录 Records/研究记录 Research Record/20261226-ssl-two-columns'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def csv_rows(path):
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def areas(t,x):
    if t == 'xor':
        return (x[:,0]>=0).astype(int)*2+(x[:,1]>=0).astype(int)
    return np.digitize(np.linalg.norm(x,axis=1),[.4698,.9302])


def load_reference(name, root):
    replay = root/'ssl-two-columns-20261226-real-only'
    old = root/'ssl-two-columns-20261226-softmatch-v2'
    newer = root/'ssl-two-columns-20261226-consistency'
    pred = {}
    for folder, ext, key, arms in ((replay,'.npy','logits',('plain','fix')),
                                     (old,'.npz','output',('soft',)),
                                     (newer,'.npz','output',('vat','mt','ema','soft99'))):
        record, = [r for r in read(folder/'complete.json')['records'] if r['name']==name]
        path = folder/(name+ext)
        require(s.sha(path)==record[key], name+' baseline')
        if ext=='.npy':
            pred.update(zip(arms,np.load(path,allow_pickle=False),strict=True))
        else:
            with np.load(path,allow_pickle=False) as a:
                if len(arms)==1:
                    pred[arms[0]] = a['logits']
                else:
                    pred.update(zip(arms,a['logits'],strict=True))
    return pred, record


def collect(folder):
    meta = read(folder/'complete.json')
    require(tuple(meta['arms']) == METHODS and meta['train']==s.sha(Path(f.__file__)) and
            meta['model']==s.sha(Path(s.__file__)) and meta['manifest']==f.INPUT_SHA, 'Protocol')
    manifest = {(r['name'],r['k']):r for r in f.inputs(s.SHARED.resolve())}
    results = {(r['name'],r['k'],r['noise']):r for r in meta['records']}
    require(len(results)==len(meta['records'])==288, 'Missing or repeated runs')
    old = {(r['task'],int(r['seed']),int(r['fold']),r['method']):r for r in
           csv_rows(REFERENCE/'consistency-folds.csv')}
    rows, audit, samples = [], [], {}
    for c,coords,y,split in s.all_inputs():
        t,seed,fold,name = (c[k] for k in ('task','seed','fold','name'))
        with np.load(s.ORIGINAL/'cases'/(name+'.npz'),allow_pickle=False) as data:
            x = data['x'][:,:12].copy()
        train, test = split['train'], split['test']
        nb = near(t,coords[test])
        require(nb.sum()==16,name+' boundary')
        ref,baseline = load_reference(name,s.SHARED)
        seeds = s.case_seed(c)
        tracers, hashes = {},{}
        for k in (5,10,70):
            li,ui = partition(train,seeds,k)
            m = manifest[name,k]
            require(s.fingerprint(li)==m['labeled'] and s.fingerprint(ui)==m['hidden'] and
                    c['sha256']==m['original'] and seeds==m['seed'],name+' indices')
            with np.load(s.SHARED/f.PREP/m['file'],allow_pickle=False) as src:
                for key,val in [('x',x[li]),('y',y[li]),('aux',x[ui]),('test',x[test])]:
                    require(np.array_equal(src[key],val),name+' '+key)
            regions = areas(t,coords[li])
            n_regions = len(set(regions))
            single = int(len(set(y[li]))==1)
            intrain = np.isin(train,li)
            covered = int(near(t,coords[train])[intrain].sum())
            audit.append(dict(task=t,seed=seed,fold=fold,k=k,unlabeled=len(ui),test=len(test),
                              labeled_positive=int(y[li].sum()),single_class=single,regions=n_regions,
                              missing_regions=(3 if t=='ring' else 4)-n_regions,
                              near_labeled=covered,input_sha=m['sha']))
            if seed==0 and fold==0 and k<70:
                samples[t,k] = (coords[li],y[li],coords[ui])
            for noise in (0,5,10):
                fallback = ''
                if (k,noise)==(70,0):
                    pred = ref
                    trace = baseline['trace']
                    init = baseline['init_sha256']
                    require(tracers.setdefault(k,(trace['labeled'],trace['draws']))==(
                        trace['labeled'],trace['draws']),name)
                else:
                    r = results[name,k,noise]
                    path = folder/r['result']
                    require(all(r[q]==m[q] for q in m) and s.sha(path)==r['output'],name+' hash')
                    tr = r['trace']
                    init = tr['init']
                    require(tracers.setdefault(k,(tr['labeled'],tr['hidden']))==(
                        tr['labeled'],tr['hidden']),name+' draws')
                    require(hashes.setdefault('xy',tr['random_xy'])==tr['random_xy'],name+' perturbation')
                    require(init==s.fingerprint(torch.nn.utils.parameters_to_vector(
                        f.initial(seeds,2+noise)).numpy()),name+' init')
                    with np.load(path,allow_pickle=False) as data:
                        pred = dict(zip(METHODS,data['logits'],strict=True))
                        log = data['losses']
                    require(log.shape==(1200,15) and np.isfinite(log).all() and
                            np.all(np.ptp(log[:,:6],axis=0)>0) and np.ptp(log[0,:6])<1e-6 and
                            ((log[:,11:14]>=0)&(log[:,11:14]<=1)).all() and
                            ((log[:,14]>=0)&(log[:,14]<=128)).all(), name+' loss trace')
                    fallback = int(log[:,14].sum())
                require(hashes.setdefault(noise,init)==init,name+' seed pairing')
                for arm in METHODS:
                    row = count_row(t,seed,fold,y[test],pred,arm,nb)
                    if (k,noise)==(70,0):
                        a = old[t,seed,fold,arm]
                        require(int(a['correct'])==row['correct'] and int(a['near_correct'])==row['near_correct']
                                and abs(float(a['nll'])-row['nll'])<1e-10,name+' reference')
                    rows.append(dict(k=k,noise=noise,d=2+noise,**row,single=single,
                                     vat_fallback=fallback if arm=='vat' else ''))
    require(len(rows)==2268,'Incomplete matrix')
    return rows,audit,samples


def calc(group, ref):
    n = len(group)
    def avg(a,key):
        return float(np.mean([r[key] for r in a]))
    def paired(a,b):
        return (avg(a,'accuracy')-avg(b,'accuracy'))*100
    def seed_delta(j):
        return paired([r for r in group if r['seed']==j],[r for r in ref if r['seed']==j])
    def delta_balanced():
        return paired([r for r in group if not r['single']],[r for r in ref if not r['single']])
    delta = paired(group,ref)
    ds = [seed_delta(i) for i in range(3)]
    nll = avg(group,'nll')
    require(n==len(ref)==18 and sum(r['n_test'] for r in group)==3000,'Fold coverage')
    vat = [r['vat_fallback'] for r in group if r['vat_fallback']!='']
    return dict(accuracy=100*avg(group,'accuracy'),gain_pp=delta,nll=nll,
                near=sum(r['near_correct'] for r in group),near_gain=sum(
                    r['near_gains_vs_plain']-r['near_losses_vs_plain'] for r in group),
                seed0=ds[0],seed1=ds[1],seed2=ds[2],gain_both_classes_pp=delta_balanced(),
                vat_fallback_pct=100*sum(vat)/(len(vat)*1200*128) if vat else '',
                meets_rule=int(delta>=1 and min(ds)>0 and nll<=avg(ref,'nll')))


def summarize(rows):
    table=[]
    for t in s.TASKS:
        for k in (5,10,70):
            for noise in (0,5,10):
                both = [r for r in rows if (r['task'],r['k'],r['noise'])==(t,k,noise)]
                ref = [r for r in both if r['method']=='plain']
                for arm in METHODS:
                    g = [r for r in both if r['method']==arm]
                    table.append(dict(task=t,k=k,noise=noise,method=arm,**calc(g,ref)))
                print(t,k,noise,' '.join(f"{r['accuracy']:.2f}({r['near']})" for r in table[-7:]))
    for r in table:
        if r['meets_rule']:
            print('meets rule',r)
    return table


def draw(summary, font, target):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    from matplotlib.patches import Rectangle

    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
                         'axes.unicode_minus':False})
    fig, ax = plt.subplots(1,2,figsize=(13.4,6.55))
    fig.subplots_adjust(top=.79,bottom=.12,left=.035,right=.98,wspace=.075)
    fig.text(.035,.923,'减少标签、加入无关列，半监督能多分对多少？',fontsize=19,color='#102f44')
    fig.text(.035,.862,'灰列为普通监督准确率。彩色列为同样本、同初值下相对普通监督的变化，单位为百分点。',fontsize=12,color='#425966')
    for a,t in zip(ax,s.TASKS):
        a.axis('off')
        a.set(xlim=(0,8.65),ylim=(9.35,-1.65))
        a.text(.02,-1.46,'Ring' if t=='ring' else 'XOR',fontsize=15,color='#102f44',va='center',weight='bold')
        edges=[0,.65,1.35,2.54,3.72,4.95,6.14,7.19,8.65]
        for j,title in enumerate(('标签','噪声','监督','FixMatch','SM .999','SM .99','VAT','Mean Teacher')):
            a.text((edges[j]+edges[j+1])/2,-.73,title,fontsize=9.3 if j==7 else 10,color='#324f60',ha='center')
        for i,(k,n) in enumerate((k,n) for k in (5,10,70) for n in (0,5,10)):
            yy=i+.16*(i//3)
            for j,val in enumerate((k,n)):
                a.text((edges[j]+edges[j+1])/2,yy,str(val),ha='center',va='center',fontsize=11,
                       color='#243947',weight='bold' if j==0 else 'normal')
            for j,method in enumerate(METHODS[:-1],2):
                row, = [r for r in summary if (r['task'],r['k'],r['noise'],r['method'])==(t,k,n,method)]
                v = row['gain_pp']
                color = '#048477' if v>0 else '#c15638'
                alpha = .08+.66*min(1,abs(v)/3)
                if j==2:
                    color,alpha = '#eaf0f4',1
                elif abs(v)<.005:
                    color,alpha = '#f5f7fa',1
                a.add_patch(Rectangle((edges[j]+.018,yy-.47),edges[j+1]-edges[j]-.036,.94,
                                      facecolor=color,alpha=alpha))
                text = f"{row['accuracy']:.2f}%" if j==2 else ('0.00' if abs(v)<.005 else f'{v:+.2f}')
                a.text((edges[j]+edges[j+1])/2,yy,text,ha='center',va='center',fontsize=10.5,
                       color='white' if j>2 and alpha>.51 and abs(v)>=.005 else '#112d42',
                       weight='bold' if j>2 and row['meets_rule'] else 'normal')
    fig.text(.035,.055,'每格 3 个数据 seed × 6 Fold。SM 为 SoftMatch。粗体表示增益至少 1 个百分点、三个 seed 都提高且平均 NLL 不升。',fontsize=10.5,color='#425966')
    with target.open('xb') as stream:
        fig.savefig(stream,format='png',dpi=125)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--font',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows,audit,samples = collect(args.run)
    table = summarize(rows)
    if args.output:
        if args.font:
            draw(table,args.font,args.output/'few-noise.png')
        for key,values in [('summary',table),('folds',rows),('coverage',audit)]:
            with (args.output/f'few-noise-{key}.csv').open('x',encoding='utf-8',newline='') as out:
                writer = csv.DictWriter(out,fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)


if __name__=='__main__':
    main()
