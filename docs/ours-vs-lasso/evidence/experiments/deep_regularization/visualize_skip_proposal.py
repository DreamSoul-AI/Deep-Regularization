"""Draw an untested shared-selector skip proposal; no training or result changes."""
from pathlib import Path
import json
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path as CurvePath

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/analyses/xor_skip_structure_20261119_v1'
BLUE='#2467a2';TEAL='#087f69';GREY='#a7b3c1';INK='#172b3c'
plt.rcParams.update({'font.size':12,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})


def node(ax,x,y,label='',color=BLUE,r=.17,fill='white',size=11):
    ax.add_patch(Circle((x,y),r,facecolor=fill,edgecolor=color,lw=1.6,zorder=6))
    if label:ax.text(x,y,label,ha='center',va='center',fontsize=size,color=INK,zorder=7)


def edge(ax,a,b,color=GREY,lw=.65,alpha=.4,arrow=False):
    if arrow:ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color=color,lw=lw,alpha=alpha,zorder=2))
    else:ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=lw,alpha=alpha,zorder=1)


def curve(ax,points,color=TEAL,lw=1.6,alpha=.8):
    path=CurvePath(points,[CurvePath.MOVETO,CurvePath.CURVE4,CurvePath.CURVE4,CurvePath.CURVE4])
    ax.add_patch(PathPatch(path,facecolor='none',edgecolor=color,lw=lw,alpha=alpha,zorder=3))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(14,8.2))
    ax.set(xlim=(0,11.8),ylim=(-1.2,6.9),aspect='equal');ax.axis('off')
    fig.suptitle('Our raw-input model + a linear skip',fontsize=22,color=INK,y=.97)
    fig.text(.5,.918,'PROPOSED STRUCTURE · not implemented or trained',ha='center',fontsize=11,color='#7a4c20')
    ys=[4.7,3.6,2.5,1.4];hs=[4.9,4.05,3.2,2.35,1.5]
    labels=[r'$x_1$',r'$x_j$',r'$\vdots$',r'$x_{512}$']
    for j,y in enumerate(ys):
        color=TEAL if j==1 else GREY
        edge(ax,(.8,y),(2,y),color,1.6,.95,True)
        for hy in hs:edge(ax,(2.25,y),(4.25,hy),color,1.5 if j==1 else .7,.9 if j==1 else .4)
        curve(ax,[(2.25,y),(2.8,6.5+j*.09),(9.9,6.5+j*.09),(10.1,3.2)],
              TEAL if j==1 else BLUE,2.2 if j==1 else .8,1 if j==1 else .2)
    for y in hs:
        for yy in hs:edge(ax,(4.25,y),(6.35,yy))
        edge(ax,(6.35,y),(8.25,3.2))
    for j,y in enumerate(ys):
        color=TEAL if j==1 else BLUE
        node(ax,.6,y,labels[j],color,.22,fill='#e5f4ee' if j==1 else 'white',size=11 if j==3 else 14)
        node(ax,2.25,y,r'$\times$',color,.21,fill='#e5f4ee' if j==1 else 'white',size=17)
        ax.text(2.25,y-.36,r'$s_j$' if j==1 else (r'$s_1$' if j==0 else (r'$s_{512}$' if j==3 else '')),ha='center',color=color,fontsize=13)
    for x in (4.25,6.35):
        for y in hs:node(ax,x,y)
        ax.text(x,1.04,r'$\vdots$',ha='center',fontsize=18,color=GREY)
    node(ax,8.25,3.2,r'$f$',BLUE,.22,size=15)
    edge(ax,(8.48,3.2),(9.85,3.2),BLUE,1.7,1,True)
    node(ax,10.1,3.2,'+',TEAL,.24,size=23)
    edge(ax,(10.36,3.2),(11.05,3.2),BLUE,1.7,1,True)
    ax.text(11.12,3.2,r'$\ell(x)$',va='center',fontsize=19,color=INK)
    ax.text(8.8,2.72,'nonlinear logit',ha='center',fontsize=12,color=BLUE)
    ax.text(7.5,5.92,r'NEW: $b^\top(s\odot x)$',ha='center',color=TEAL,fontsize=17,
            bbox={'facecolor':'white','edgecolor':'none','pad':3})
    ax.text(7.5,5.52,'direct input-to-output connections',ha='center',color=TEAL,fontsize=12,
            bbox={'facecolor':'white','edgecolor':'none','pad':2})
    ax.text(3.17,4.34,r'$W_{:,j}$',ha='center',color=TEAL,fontsize=14,rotation=26,
            bbox={'facecolor':'white','edgecolor':'none','pad':1,'alpha':.9})
    for x,label in ((.6,'512 raw\ninputs'),(2.25,'512 shared\nscales'),(4.25,'32 ReLU'),(6.35,'32 ReLU')):
        ax.text(x,.64,label,ha='center',va='top',fontsize=11,color=INK)
    ax.text(6.0,-.05,r'$\ell(x)=f_W(s\odot x)+b^\top(s\odot x)$',ha='center',fontsize=20,color=INK)
    ax.text(6.0,-.65,r'Selector: $g_j=s_j\sqrt{\|W_{:,j}\|_2^2+b_j^2}$    |    Rank with $|g_j|$',
            ha='center',fontsize=16,color=TEAL)
    fig.text(.5,.035,'One highlighted input j feeds both branches. Its shared selector includes both outgoing weight groups.',
             ha='center',fontsize=11,color=INK)
    fig.subplots_adjust(top=.87,bottom=.09,left=.02,right=.98)
    for ext in ('png','svg','pdf'):fig.savefig(OUT/f'proposed_skip.{ext}',dpi=190)
    plt.close(fig)
    record=dict(status='concept_only_no_training',date='2026-11-19',
                forward='logit=f_W(s*x)+sum_j b_j*s_j*x_j',
                old_raw_gate='g_j=s_j*norm(W[:,j],2)',
                proposed_gate='g_j=s_j*sqrt(norm(W[:,j],2)^2+b_j^2)',
                initialization='b=0; reuse existing s and neural weights',
                scope='A skip branch plus joint gate-norm proposal; no hierarchy constraint or standalone L1.',
                source_files={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
                    'src/deep_regularization/models/gated_mlp.py','src/deep_regularization/training/admm.py',
                    'results/studies/xor_components_20261109_v1/SUMMARY.md',
                    'results/studies/xor_components_20261109_v1/source_snapshot/vendor/lassonet/model.py')})
    (OUT/'proposal.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(OUT)


if __name__=='__main__':main()
