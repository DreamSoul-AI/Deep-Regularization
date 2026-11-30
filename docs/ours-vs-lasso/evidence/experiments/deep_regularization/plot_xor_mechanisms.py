"""Render saved-evidence figures. No training, checkpoint selection, or refitting."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/analyses/xor_mechanisms_20261118_v1'
BLUE, ORANGE, GREEN, GREY = '#2166ac', '#c45a17', '#278269', '#72777e'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'medium', 'savefig.facecolor': 'white', 'pdf.fonttype': 42})


def save(fig, name):
    fig.savefig(OUT / 'figures' / (name + '.png'), dpi=160, bbox_inches='tight')
    fig.savefig(OUT / 'figures' / (name + '.pdf'), bbox_inches='tight')
    plt.close(fig)


def box(ax, x, y, w, h, text, color, size=11):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012',
                              linewidth=1,edgecolor=color,facecolor=color+'0D'))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,color='#17212b')


def arrow(ax, a, b, color=GREY, style='-', connection='arc3'):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,
                                linewidth=1.2,color=color,linestyle=style,connectionstyle=connection))


def architecture():
    fig, axes = plt.subplots(1,2,figsize=(15,9.2))
    for ax in axes: ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    a,b=axes
    a.set_title('LassoNet: joint shrinkage and coupling',color=BLUE,pad=15,fontsize=15)
    b.set_title('Ours: effective gates and split RatioNorm updates',color=ORANGE,pad=15,fontsize=15)
    box(a,.03,.77,.18,.10,'512 inputs\ntrain z-score',BLUE)
    box(a,.31,.88,.26,.08,r'Skip weights $\beta$',BLUE)
    box(a,.29,.70,.29,.11,'First layer W₁\n32 units + ReLU',BLUE)
    box(a,.66,.70,.29,.11,'32 units + ReLU\n2 output logits',BLUE)
    a.text(.81,.92,'+',ha='center',va='center',fontsize=24,color=BLUE)
    arrow(a,(.21,.84),(.31,.92));arrow(a,(.21,.80),(.29,.755))
    arrow(a,(.58,.755),(.66,.755));arrow(a,(.57,.92),(.78,.92));arrow(a,(.81,.81),(.81,.895))
    arrow(a,(.44,.88),(.44,.81),BLUE,'--')
    a.text(.04,.64,r'Coupling: $\max_i|W_{1,ij}|\leq10\|\beta_{:j}\|_2$',fontsize=12)
    a.text(.04,.60,'Zero skip group ⇒ zero nonlinear input column.',fontsize=11)
    box(a,.03,.47,.92,.09,'Cross-entropy step → joint proximal step on β and W₁\nEvery minibatch; not a separate auxiliary selector',BLUE)
    a.text(.04,.42,'Historical reference penalty: λ Σⱼ ‖β[:,j]‖₂',fontsize=12)
    a.text(.04,.385,'Its group-L1 is shown for comparison; none is added to ours.',fontsize=10,color=GREY)
    box(a,.03,.26,.92,.09,'300 dense Adam updates (λ=0, hierarchy still applied)\n→ 395 λ points × 60 SGD updates, with momentum',BLUE)
    a.text(.04,.205,'λ increases; weights continue across path points.',fontsize=11)
    box(a,.03,.075,.92,.09,'Declared readout: first feature-removal point\nSecondary: skip norm at the last nonempty point',BLUE)
    b.text(.04,.93,'Affine inputs → local pairs [xⱼ, xⱼ²]',fontsize=12)
    box(b,.03,.76,.24,.11,'Feature blocks\nscaled by sⱼ',ORANGE)
    box(b,.36,.76,.26,.11,'32 units\n+ ReLU',ORANGE)
    box(b,.71,.76,.26,.11,'32 + ReLU\n1 output logit',ORANGE)
    arrow(b,(.27,.815),(.36,.815));arrow(b,(.62,.815),(.71,.815))
    b.text(.04,.69,r'Effective feature score: $g_j=s_j\|W_j\|_F$',fontsize=12)
    b.text(.04,.645,'The predictor uses the full signed feature blocks.',fontsize=11)
    box(b,.03,.47,.92,.12,'10 Adam minibatches with BCE + consensus\n→ z = RatioNorm prox(g + u; C / ρ)\n→ u ← u + g − z',ORANGE)
    b.text(.04,.42,r'Penalty: $C\|z\|_1/\|z\|_2$; consensus: $\rho\|g-z+u\|^2/2$',fontsize=11)
    b.text(.04,.385,'z is not copied into g or used to mask the input weights.',fontsize=11)
    box(b,.03,.26,.92,.09,'24,000 Adam updates; 2,400 prox/dual updates\nC=.01, ρ=1, learning rate=.001',ORANGE)
    b.text(.04,.205,'Weights, Adam moments and z/u continue throughout.',fontsize=11)
    box(b,.03,.075,.92,.09,'Declared readout: final |g|\nTop-2 original features with nonzero scores',ORANGE)
    fig.suptitle('The matched XOR512 comparison: model → update → feature ranking',fontsize=18,y=1.02)
    fig.text(.5,.005,'Same two datasets, 720 fit rows and actual minibatches; equal updates do not match FLOPs.\nLassoNet uses official 0.0.20 model/prox in our fixed-budget loop, not its original early-stopped path.',ha='center',fontsize=11,color=GREY)
    fig.subplots_adjust(wspace=.12,bottom=.09)
    save(fig,'model_and_training')


def main():
    (OUT/'figures').mkdir(exist_ok=True,parents=True)
    architecture()
    data=json.loads((OUT/'trajectories.json').read_text())
    lookup={(j['arm'],j['instance']):j for j in data['components']}
    fig,axes=plt.subplots(2,2,figsize=(13,7.5),sharex=True,sharey=True)
    for i in (1,2):
        l=lookup['lasso_reference',i];c=lookup['current_affine',i]
        ax=axes[i-1,0];rows=l['rows'];x=np.array([r['updates'] for r in rows])
        y=np.array([r['recall']['value'] if r['active'] else np.nan for r in rows])
        ax.step(x,y,where='post',color=BLUE,lw=2,label='Nonzero skip-norm Recall@2 (diagnostic)')
        path=rows[2:];px=[r['updates'] for r in path]
        lo=[r['prefix']['lower'] for r in path];hi=[r['prefix']['upper'] for r in path]
        ax.fill_between(px,lo,hi,step='post',color=BLUE,alpha=.12,label='First-removal prefix: tie bounds')
        ax.step(px,lo,where='post',color=BLUE,lw=1,ls='--',label='First-removal prefix: guaranteed Recall@2')
        ax.scatter([24000],[l['final']['value']],marker='D',color=BLUE,zorder=5,s=45)
        empty=l['summary']['first_empty']
        if empty:
            ax.axvspan(empty,24000,color=GREY,alpha=.08)
            ax.text((empty+24000)/2,.50,'No active inputs;\nremoval scores\nretained',ha='center',color=GREY,fontsize=8)
        ax.set_title(f'LassoNet · instance {i} · declared final 100%')
        ax=axes[i-1,1];rows=c['rows']
        ax.step([r['updates'] for r in rows],[r['recall']['value'] for r in rows],where='post',color=ORANGE,lw=2,label='Effective gate |g|')
        ax.step([r['updates'] for r in c['auxiliary']],[r['recall']['value'] for r in c['auxiliary']],where='post',color=GREY,lw=1,ls=':',label='Auxiliary |z| (diagnostic)')
        ax.scatter([24000],[c['final']['value']],marker='D',color=ORANGE,zorder=5,s=45)
        ax.set_title(f'Ours · instance {i} · declared final 0%')
        for ax in axes[i-1]:
            ax.set(ylim=(-.06,1.08),xlim=(0,24500),yticks=[0,.5,1],ylabel='Recall@2')
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y,p:f'{y:.0%}'))
            ax.grid(alpha=.18);ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x/1000:g}k'))
    for ax in axes[-1]:ax.set_xlabel('Neural updates (same scale)')
    axes[0,0].legend(loc='lower right',fontsize=8,framealpha=.95)
    axes[0,1].legend(loc='upper right',fontsize=9)
    fig.suptitle('When does feature recovery appear? Saved trajectories at equal update counts',fontsize=15,y=1.01)
    fig.text(.5,.005,'Retrospective diagnostics only: no early checkpoint, path point or alternative readout was selected.\nShaded first-removal intervals represent unresolved ties; their upper edge is not learned recovery. Diamonds mark declared final results.',ha='center',fontsize=10,color=GREY)
    fig.tight_layout(rect=(0,.06,1,.98));save(fig,'recall_progress')

    fig,axes=plt.subplots(2,2,figsize=(13,7.5),sharex=True,sharey=True)
    for i in (1,2):
        for col,arm in enumerate(('lasso_reference','current_affine')):
            ax=axes[i-1,col];j=lookup[arm,i];rows=j['rows']
            for f,color in ((0,BLUE),(1,ORANGE)):
                x=[r['updates'] for r in rows]
                lower=[r['true_rank_bounds'][f][0] if r['active'] else np.nan for r in rows]
                upper=[r['true_rank_bounds'][f][1] if r['active'] else np.nan for r in rows]
                ax.step(x,upper,where='post',color=color,lw=1.5,label=f'True feature {j["support"][f]}')
                ax.fill_between(x,lower,upper,step='post',color=color,alpha=.15)
            ax.axhspan(.8,2,color=GREEN,alpha=.10)
            ax.set(yscale='log',ylim=(550,.8),xlim=(0,24500),yticks=[1,2,8,32,128,512],ylabel='Feature rank (1 is best)',
                   title=f'{"LassoNet skip norm" if col==0 else "Our effective gate"} · instance {i}')
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y,p:f'{y:g}'))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x/1000:g}k'))
            ax.grid(alpha=.15);ax.legend(loc='lower right',fontsize=9)
    for ax in axes[-1]:ax.set_xlabel('Neural updates')
    fig.suptitle('Do the true features ever reach the top? Rank is an explanatory diagnostic',fontsize=15,y=1.01)
    fig.text(.5,.005,'Green band = Top-2. Exact ties show rank intervals. LassoNet curves end when no input remains active.\nThese trajectories explain the frozen Recall@2 outcomes; they do not select a new checkpoint.',ha='center',fontsize=10,color=GREY)
    fig.tight_layout(rect=(0,.06,1,.98));save(fig,'true_feature_ranks')

    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for i,ax in enumerate(axes,1):
        for arm,label,color in [('lasso_reference','LassoNet active skip groups',BLUE),('current_affine','Our nonzero gates',ORANGE)]:
            rows=lookup[arm,i]['rows']
            ax.step([r['updates'] for r in rows],[r['active'] for r in rows],where='post',color=color,label=label,lw=2)
        rows=lookup['current_affine',i]['auxiliary']
        ax.step([r['updates'] for r in rows],[r['active'] for r in rows],where='post',color=GREY,label='Our nonzero auxiliary entries',ls=':')
        ax.set(title=f'Instance {i}',xlabel='Neural updates',yscale='symlog',ylim=(-.1,650),yticks=[0,2,8,32,128,512])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y,p:f'{y:g}'));ax.grid(alpha=.18)
    axes[0].set_ylabel('Nonzero input coordinates');axes[1].legend(fontsize=9)
    fig.suptitle('Intervention diagnostic: what is actually being removed?',fontsize=15)
    fig.text(.5,.005,'Support size is not a success metric. Dense models can recover Top-K; this figure describes the update mechanism only.',ha='center',fontsize=10,color=GREY)
    fig.tight_layout(rect=(0,.06,1,.96));save(fig,'support_diagnostic')
    # Show the actual controlled interventions, retaining unresolved ties.
    arms=[('lasso_reference','LassoNet reference'),('lasso_affine','LassoNet: affine inputs'),
          ('lasso_no_skip','LassoNet: no additive skip'),('lasso_no_hierarchy','LassoNet: no hierarchy'),
          ('lasso_reset_optimizer','LassoNet: reset optimizer'),('lasso_cold_restart','LassoNet: reset weights + optimizer'),
          ('current_affine','Ours: affine inputs'),('current_zscore','Ours: z-score inputs')]
    fig,axes=plt.subplots(1,2,figsize=(12,5.8),sharey=True)
    for i,ax in enumerate(axes,1):
        for n,(arm,label) in enumerate(arms):
            r=lookup[arm,i]['final'];color=BLUE if arm.startswith('lasso') else ORANGE
            if r['upper']>r['lower']:
                ax.plot([r['lower'],r['upper']],[n,n],color=GREY,lw=2)
                ax.scatter([r['lower'],r['upper']],[n,n],marker='|',color=GREY,s=120)
                ax.text(.5,n-.16,'512-way tie: unresolved',ha='center',fontsize=9,color=GREY)
            else:ax.scatter(r['value'],n,color=color,s=55,zorder=3)
        ax.set(xlim=(-.07,1.07),ylim=(7.6,-.7),xticks=[0,.5,1],yticks=range(8),
               yticklabels=[label for _,label in arms],xlabel='Declared final Recall@2',title=f'Instance {i}')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.0%}'));ax.grid(axis='x',alpha=.2)
    fig.suptitle('Which removals changed recovery in the matched component study?',fontsize=15)
    fig.text(.5,.005,'Cold restart restores the same dense weights at each path point. Compare it with optimizer reset to isolate weight continuation.\nNo-hierarchy has 0–100% exact tie bounds; a favorable feature-ID tie-break is not evidence of recovery.',ha='center',fontsize=10,color=GREY)
    fig.tight_layout(rect=(0,.08,1,.96));save(fig,'component_evidence')

    pathlookup={(j['arm'],j['instance']):j for j in data['path']}
    fig,axes=plt.subplots(2,2,figsize=(13,6.6),sharex=True,sharey=True)
    for i in (1,2):
        for col,family in enumerate(('current','hierarchy')):
            ax=axes[i-1,col]
            for suffix,color,label in [('fixed1',ORANGE,'Fixed C=1'),('ramp',BLUE,'Predetermined ramp to C=1')]:
                rows=pathlookup[family+'_'+suffix,i]['rows']
                ax.step([r['updates'] for r in rows],[r['recall']['value'] for r in rows],where='post',color=color,lw=1.4,label=label)
            ax.set(ylim=(-.06,1.06),xlim=(0,24500),yticks=[0,.5,1],ylabel='Recall@2',
                   title=f'{"Current |g|" if family=="current" else "M10 hierarchy |θ|"} · instance {i}')
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y,p:f'{y:.0%}'))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x/1000:g}k'));ax.grid(alpha=.18)
    axes[0,0].legend(loc='upper right',fontsize=9)
    for ax in axes[-1]:ax.set_xlabel('Neural updates')
    fig.suptitle('Separate follow-up cohort: stronger fixed C briefly recovers one feature, not both',fontsize=15,y=1.01)
    fig.text(.5,.005,'Different datasets from the component comparison. Every declared final result remains 0%.\nSaved epoch diagnostics do not authorize choosing checkpoints with the true support.',ha='center',fontsize=10,color=GREY)
    fig.tight_layout(rect=(0,.08,1,.98));save(fig,'ratio_path_progress')
    print('Rendered six figure pairs (PNG/PDF).')


if __name__=='__main__':main()
