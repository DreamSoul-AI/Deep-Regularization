"""Draw actual connection graphs and inspect saved score separation. No training."""
from pathlib import Path
import hashlib
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/analyses/xor_mechanisms_20261118_v1'
STUDY = ROOT / 'results/studies/xor_components_20261109_v1'
BLUE, ORANGE, TEAL, GREY = '#2166ac', '#c45a17', '#168b80', '#aab3be'
INK = '#17212b'
plt.rcParams.update({'font.size': 11, 'savefig.facecolor': 'white',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none'})


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def save(fig, name, svg=False):
    for ext in (['png', 'pdf', 'svg'] if svg else ['png', 'pdf']):
        fig.savefig(OUT/'figures'/f'{name}.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def neuron(ax, xy, label='', color=BLUE, radius=.16, fill='white', size=10):
    ax.add_patch(Circle(xy, radius, facecolor=fill, edgecolor=color, lw=1.5, zorder=6))
    if label: ax.text(*xy, label, ha='center', va='center', fontsize=size, color=INK, zorder=7)


def edge(ax, a, b, color=GREY, width=.7, alpha=.55, arrow=False):
    if arrow:
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,
                                    color=color,lw=width,alpha=alpha,zorder=2))
    else: ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=width,alpha=alpha,zorder=1)


def curve(ax, points, color, width=1.2, alpha=.8, dashed=False):
    path=MplPath(points,[MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4])
    ax.add_patch(PathPatch(path,facecolor='none',edgecolor=color,lw=width,
                           alpha=alpha,ls='--' if dashed else '-',zorder=3))


def actual_network():
    fig,axes=plt.subplots(1,2,figsize=(18,8.3))
    for ax in axes:
        ax.set(xlim=(-.05,10),ylim=(-1.6,7.35),aspect='equal');ax.axis('off')
    a,b=axes
    ys=[4.9,3.7,2.5,1.3]
    hs=[5.1,4.1,3.1,2.1,1.1]
    labels=[r'$x_1$',r'$x_2$',r'$x_j$',r'$x_{512}$']
    a.set_title('LassoNet · skip coefficients control input connections',fontsize=15,color=BLUE,pad=15)
    # Actual dense connections, with one feature's nonlinear fan highlighted.
    for k,y in enumerate(ys):
        for hy in hs: edge(a,(.65,y),(3.05,hy),TEAL if k==2 else GREY,1.35 if k==2 else .65,.9 if k==2 else .38)
    for y in hs:
        for hy in hs: edge(a,(3.05,y),(5.15,hy))
        for oy in (3.9,2.3):edge(a,(5.15,y),(7.1,oy))
    # The input-to-logit skip connections bypass both hidden layers.
    for k,y in enumerate(ys):
        col=TEAL if k==2 else BLUE
        curve(a,[(.65,y),(1.0,7.0+k*.06),(8.5,7.0+k*.06),(8.55,3.9)],col,1.7 if k==2 else .65,.95 if k==2 else .2)
        curve(a,[(.65,y),(1.0,-.25-k*.04),(8.4,-.25-k*.04),(8.55,2.3)],col,1.7 if k==2 else .65,.95 if k==2 else .2)
    for k,y in enumerate(ys):neuron(a,(.65,y),labels[k],TEAL if k==2 else BLUE,.20, '#e5f4ef' if k==2 else 'white')
    for x in (3.05,5.15):
        for y in hs:neuron(a,(x,y),radius=.15)
        a.text(x,.63,'⋮',ha='center',fontsize=19,color=GREY)
    for k,y in enumerate((3.9,2.3)):
        neuron(a,(7.1,y),radius=.18)
        edge(a,(7.3,y),(8.35,y),BLUE,1.1,1,True)
        neuron(a,(8.55,y),'+',BLUE,.19,size=16)
        edge(a,(8.76,y),(9.3,y),BLUE,1.1,1,True)
        a.text(9.43,y,rf'$\ell_{k}$',va='center',fontsize=14)
    for x,label in [(.65,'512 inputs'),(3.05,'32 ReLU'),(5.15,'32 ReLU'),(7.1,'2 logits')]:
        a.text(x,5.65,label,ha='center',fontsize=11,bbox={'facecolor':'white','edgecolor':'none','pad':1,'alpha':.8})
    a.text(4.9,6.65,r'Skip: $\beta_{0j}x_j$ and $\beta_{1j}x_j$',ha='center',color=TEAL,fontsize=12)
    a.text(1.65,2.65,r'$W_{1,:,j}$',color=TEAL,fontsize=12,rotation=34)
    a.text(4.9,-.40,r'$\max_i|W_{1,ij}|\leq M\|\beta_{:j}\|_2$',ha='center',color=TEAL,fontsize=15)
    a.text(4.9,-1.10,'Joint prox changes the green fan and skip group together.\nZero skip group forces that input fan to zero.',ha='center',fontsize=11,color=INK)

    b.set_title('Ours · one shared gate per raw/square input pair',fontsize=15,color=ORANGE,pad=15)
    for k,y in enumerate(ys):
        color=TEAL if k==2 else GREY
        for dy in (.24,-.24):
            edge(b,(.4,y),(1.65,y+dy),color,1.3 if k==2 else .7,.9)
            edge(b,(1.8,y+dy),(2.55,y+dy),color,1.3 if k==2 else .7,.9)
            for hy in hs:edge(b,(2.75,y+dy),(4.45,hy),color,1.25 if k==2 else .6,.8 if k==2 else .28)
    for y in hs:
        for hy in hs:edge(b,(4.45,y),(6.55,hy))
        edge(b,(6.55,y),(8.65,3.1))
    for k,y in enumerate(ys):
        color=TEAL if k==2 else ORANGE
        neuron(b,(.4,y),labels[k],color,.20,'#e5f4ef' if k==2 else 'white')
        for dy in (.24,-.24):
            channel_label=(r'$x_j$' if dy>0 else r'$x_j^2$') if k==2 else ''
            neuron(b,(1.65,y+dy),channel_label,color=color,radius=.18 if k==2 else .13,size=9)
            neuron(b,(2.65,y+dy),'×',color,.13,size=10)
        b.plot([2.65,2.65],[y-.11,y+.11],ls=':',color=color,lw=1.4,zorder=3)
        b.text(2.65,y+.48,rf'$s_{{{[1,2,"j",512][k]}}}$',ha='center',fontsize=11,color=color)
    b.text(1.65,5.75,r'$x_j,\ x_j^2$',ha='center',fontsize=12)
    b.text(2.65,6.15,'shared gate',ha='center',fontsize=10,color=ORANGE)
    for x in (4.45,6.55):
        for y in hs:neuron(b,(x,y),color=ORANGE,radius=.15)
        b.text(x,.63,'⋮',ha='center',fontsize=19,color=GREY)
    neuron(b,(8.65,3.1),color=ORANGE,radius=.19)
    edge(b,(8.85,3.1),(9.4,3.1),ORANGE,1.1,1,True)
    b.text(9.5,3.1,r'$\ell$',va='center',fontsize=14)
    for x,label in [(4.45,'32 ReLU'),(6.55,'32 ReLU'),(8.65,'1 logit')]:b.text(x,5.65,label,ha='center',fontsize=11)
    b.text(3.3,2.66,r'$W_{:,j,:}$',color=TEAL,fontsize=12,rotation=35)
    b.text(4.9,-.10,r'$g_j=s_j\|W_{:,j,:}\|_F$',ha='center',color=TEAL,fontsize=15)
    b.text(4.9,-.65,'Score is derived from the shared gate and both weight columns.\nThe auxiliary z is not a forward-pass gate or input mask.',ha='center',fontsize=11,color=INK)
    b.text(4.9,-1.25,r'Neural feedback: $\frac{\rho}{2}\|g-z+u\|^2$;  RatioNorm acts on $z$.',ha='center',fontsize=12,color=ORANGE)
    fig.suptitle('Actual connections: the highlighted feature is j, not a known true feature',fontsize=17,y=.98)
    fig.text(.5,.025,'Representative neurons are drawn; all stated layers are fully connected. Biases omitted. Our normalization/rescaling cancels algebraically.\nSolid lines are forward connections. Teal highlights one feature’s connections; it does not encode measured importance.',ha='center',fontsize=11,color='#66717d')
    fig.subplots_adjust(wspace=.08,top=.86,bottom=.12)
    save(fig,'actual_network',svg=True)


def detail_row(scores, ids, support, updates):
    s=np.asarray(scores,float); order=[int(np.flatnonzero(ids==f)[0]) for f in support]
    q2=float(np.partition(s,-2)[-2]); noise=float(s[~np.isin(ids,support)].max())
    return {'updates':int(updates),'true_scores':s[order].tolist(),'top2_cutoff':q2,'strongest_noise':noise,
            'ratio_to_cutoff':(s[order]/q2).tolist() if q2>0 else None,
            'rank_bounds':[[int((s>s[j]).sum())+1,int((s>=s[j]).sum())] for j in order],
            'nonzero':int((s>0).sum())}


def extract_detail():
    prior=read(OUT/'artifact_manifest.json')
    assert sha(OUT/'trajectories.json')==prior['files']['trajectories.json']
    frozen=read(STUDY/'freeze.json'); completed=read(STUDY/'completion.json')
    assert sha(STUDY/'freeze.json')=='b4210308d7a3c078c7f9302f774443ef8a8e158a620b1864419c3c3fccf71e5d'
    study=read(STUDY/'study.json'); verified={}; details=[]
    for job in study['jobs']:
        if job['arm'] not in ('lasso_reference','current_affine'):continue
        is_lasso=job['arm']=='lasso_reference'; d=STUDY/'jobs'/job['job_id']
        input_name='inputs/'+job['input']; file_name='path.jsonl' if is_lasso else 'history.jsonl'
        for rel,expected in [(input_name,frozen['files'][input_name]),(f'jobs/{job["job_id"]}/{file_name}',completed['files'][f'jobs/{job["job_id"]}/{file_name}'])]:
            assert sha(STUDY/rel)==expected,rel;verified[rel]=expected
        with np.load(STUDY/input_name) as inp:ids=inp['original_feature_ids'];support=inp['support']
        rows=[];aux=[]
        with (d/file_name).open(encoding='utf-8') as f:
            for line in f:
                r=json.loads(line)
                if is_lasso:rows.append(detail_row(r['norm'],ids,support,r['updates']))
                else:
                    rows.append(detail_row(np.abs(r['g']),ids,support,r['global_step']))
                    aux.append(detail_row(np.abs(r['z']),ids,support,r['global_step']))
        details.append({'job_id':job['job_id'],'arm':job['arm'],'instance':job['instance'],
                        'support':support.tolist(),'rows':rows,'auxiliary':aux})
    # Independent rank cross-check against the already verified reconstruction.
    old=read(OUT/'trajectories.json')['components']
    for j in details:
        source=next(k for k in old if k['job_id']==j['job_id'])
        keyed={r['updates']:r for r in source['rows']}
        assert all(r['rank_bounds']==keyed[r['updates']]['true_rank_bounds'] for r in j['rows'])
    result={'scope':'Saved-score diagnostics only; no checkpoint selection or training.',
            'source_sha256':sha(__file__),'verified_inputs_and_scores':verified,'jobs':details}
    (OUT/'ranking_detail.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return details


def score_plot(data):
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True)
    for i in (1,2):
        for col,arm in enumerate(('lasso_reference','current_affine')):
            ax=axes[i-1,col];j=next(j for j in data if j['arm']==arm and j['instance']==i)
            rows=j['rows'];x=[r['updates'] for r in rows]
            for f,color in ((0,BLUE),(1,ORANGE)):
                ratios=[r['ratio_to_cutoff'][f] if r['ratio_to_cutoff'] is not None and r['ratio_to_cutoff'][f]>0 else np.nan for r in rows]
                ax.plot(x,ratios,color=color,lw=1.5,label=f'True feature {j["support"][f]}',drawstyle='steps-post')
            ax.axhline(1,color=TEAL,lw=1.2,ls='--');ax.axhspan(1,3,color=TEAL,alpha=.07)
            ax.set(yscale='log',ylim=(1e-11,3),xlim=(0,24500),yticks=[1,1e-2,1e-4,1e-6,1e-8,1e-10],
                   ylabel='True score / Top-2 cutoff',title=f'{"LassoNet skip norm" if col==0 else "Our effective gate"} · instance {i}')
            ax.grid(alpha=.17);ax.legend(loc='lower left',fontsize=10)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v/1000:g}k'))
            if col==0:
                ax.text(10500,1e-5,'1 = reaches the current cutoff\n0.01 = score is 100× smaller',ha='center',color='#66717d',fontsize=10)
                end=next(r['updates'] for r in rows if not r['nonzero'])
                ax.axvspan(end,24000,color=GREY,alpha=.1)
    for ax in axes[-1]:ax.set_xlabel('Neural updates')
    fig.suptitle('Is the true feature close to the Top-2 cutoff—or orders of magnitude below it?',fontsize=15,y=1.01)
    fig.text(.5,.005,'Each cutoff is the second-highest score in that model at that saved step. Log scale; curves are not smoothed.\nEquality can include ties; use exact rank bounds for recovery. Empty LassoNet support has no score ratio. This is a diagnostic, not a new readout.',ha='center',fontsize=10,color='#66717d')
    fig.tight_layout(rect=(0,.075,1,.98));save(fig,'score_distance_trajectories')


def absolute_scores(data):
    fig,axes=plt.subplots(1,2,figsize=(13,4.7),sharex=True,sharey=True)
    for i,ax in enumerate(axes,1):
        j=next(j for j in data if j['arm']=='current_affine' and j['instance']==i)
        rows=j['rows'];x=[r['updates'] for r in rows]
        for f,color in ((0,BLUE),(1,ORANGE)):
            ax.plot(x,[r['true_scores'][f] for r in rows],color=color,label=f'True feature {j["support"][f]}',lw=1.2)
        ax.plot(x,[r['top2_cutoff'] for r in rows],color=INK,label='Top-2 cutoff',lw=1.4)
        ax.plot(x,[r['strongest_noise'] for r in rows],color=GREY,ls='--',label='Strongest irrelevant feature',lw=1)
        ax.set(yscale='log',ylim=(1e-8,20),xlim=(0,24500),title=f'Our effective gates · instance {i}',xlabel='Neural updates')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v/1000:g}k'))
        ax.grid(alpha=.17);ax.legend(loc='lower left',fontsize=9)
    axes[0].set_ylabel('Absolute effective gate score |g|')
    fig.suptitle('Both sides of the gap: competing scores grow while true-feature scores shrink and rebound',fontsize=14)
    fig.text(.5,.005,'Raw score units are meaningful within these current-method runs; do not compare their scale directly with LassoNet skip norms.',ha='center',fontsize=10,color='#66717d')
    fig.tight_layout(rect=(0,.05,1,.96));save(fig,'absolute_gate_scores')


def main():
    actual_network()
    detail=extract_detail()
    score_plot(detail)
    absolute_scores(detail)
    for j in detail:
        rows=[r for r in j['rows'] if r['ratio_to_cutoff'] is not None]
        print(j['arm'],j['instance'],json.dumps({'first':rows[0],'last':rows[-1]}),flush=True)


if __name__=='__main__':main()
