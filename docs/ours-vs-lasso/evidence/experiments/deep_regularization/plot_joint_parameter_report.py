"""Draw two report figures from verified saved Top-K results; never train."""
from pathlib import Path
from collections import defaultdict
import json
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
import numpy as np
from plot_dense_topk_lines import load_verified, read, sha

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'results/studies/dense_grid_20261029_v1'
OUT = ROOT / 'results/figures/dense_topk_lines_20261030'
FONT_PATH = Path('C:/Windows/Fonts/msyh.ttc')
fontManager.addfont(str(FONT_PATH))
FONT = FontProperties(fname=str(FONT_PATH)).get_name()
plt.rcParams.update({'font.family': FONT, 'axes.unicode_minus': False, 'font.size': 15,
                     'axes.labelsize': 16, 'axes.titlesize': 17, 'xtick.labelsize': 14,
                     'ytick.labelsize': 14, 'figure.dpi': 150, 'savefig.dpi': 260})
TEAL, BLUE, ORANGE = '#006B5B', '#0072B2', '#D55E00'


def main():
    completion_before = sha(STUDY / 'completion.json')
    rows, result_hashes = load_verified(STUDY)
    previous = read(OUT / 'provenance.json')
    assert result_hashes == previous['source_result_hashes']
    main_rows = [r for r in rows if r['region'] == 'main']
    cs = sorted({r['C'] for r in main_rows})
    rhos = sorted({r['rho'] for r in main_rows})
    lrs = sorted({r['lr'] for r in main_rows})
    grouped = defaultdict(list)
    for r in main_rows:
        grouped[(r['C'], r['rho'], r['lr'])].append(r)
    assert len(grouped) == 125
    assert all({(r['task'], r['instance']) for r in v} == {('ring', 1), ('ring', 2), ('xor', 1), ('xor', 2)} for v in grouped.values())
    planes = {c: {(ri, li) for ri, rho in enumerate(rhos) for li, lr in enumerate(lrs)
                  if all(r['recall_at_2'] == 1 for r in grouped[c, rho, lr])} for c in cs}
    counts = [len(planes[c]) for c in cs]
    assert counts == [11, 10, 10, 4, 4]
    assert len(planes[cs[3]] & planes[cs[4]]) == 1
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.35))
    fig.subplots_adjust(left=.085, right=.985, bottom=.125, top=.79, wspace=.26, hspace=.47)
    fig.suptitle('不同 C 下的联合成功区域', fontsize=22, fontweight='bold', y=.975)
    fig.text(.5, .91, '每个格点固定一个 rho 和学习率组合；只展示实测网格', ha='center', fontsize=15)
    for ax, c in zip(axes.flat, cs):
        for ri in range(5):
            for li in range(5):
                passed = (ri, li) in planes[c]
                if passed:
                    ax.scatter(li, ri, marker='s', s=320, color=TEAL, edgecolors='none', zorder=3)
                else:
                    ax.plot(li, ri, marker='_', markersize=13, markeredgewidth=2.2, color='#B2BBC2', zorder=3)
        ax.set_xlim(-.5, 4.5)
        ax.set_ylim(-.5, 4.5)
        ax.set_aspect('equal')
        ax.set_xticks(range(5), [f'{math.log10(x):g}' for x in lrs])
        ax.set_yticks(range(5), [f'{math.log10(x):g}' for x in rhos])
        ax.set_xticks(np.arange(-.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 5, 1), minor=True)
        ax.grid(which='minor', color='#E1E6EA', linewidth=.7)
        ax.tick_params(axis='both', which='both', length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_color('#CED6DB')
        ax.set_title(f'C = {c:.4g}\n{len(planes[c])}/25 个组合成功', fontsize=16, pad=10)
    legend_ax = axes.flat[5]
    legend_ax.axis('off')
    handles = [Line2D([], [], marker='s', linestyle='None', color=TEAL, markersize=13,
                      label='四个实例均为 100%'),
               Line2D([], [], marker='_', linestyle='None', color='#A6AFB7', markersize=13,
                      markeredgewidth=2.2, label='未同时达到 100%')]
    legend_ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(.0,.87), frameon=False,
                     fontsize=14, handlelength=1.3, labelspacing=1.1, borderaxespad=0)
    legend_ax.text(.03,.42,'Ring 两个实例\nXOR 两个实例', fontsize=15, va='top', transform=legend_ax.transAxes)
    legend_ax.text(.03,.025,'灰色不代表每次恢复率均为 0', fontsize=12.5, color='#475569', transform=legend_ax.transAxes)
    fig.supxlabel(r'$\log_{10}$(学习率)', fontsize=17, y=.055)
    fig.supylabel(r'$\log_{10}$(rho)', fontsize=17, x=.018)
    fig.text(.5,.018,'p = 128；每任务两个已观察实例；四实例联合判据；不对格点之间作插值',
             ha='center', fontsize=12.5, color='#475569')
    plane_path = OUT / '08_topk_joint_C_planes.png'
    fig.savefig(plane_path, facecolor='white')
    plt.close(fig)

    selected_cs, selected_rhos, selected_lrs = [cs[3],cs[4]], [rhos[0],rhos[2]], [lrs[2],lrs[3]]
    cube = {}
    for c in selected_cs:
        for rho in selected_rhos:
            for lr in selected_lrs:
                pair = sorted([r for r in grouped[c,rho,lr] if r['task']=='ring'], key=lambda r:r['instance'])
                assert len(pair)==2
                cube[c,rho,lr] = [r['recall_at_2']*100 for r in pair]
    expected = [[[25,50],[100,75]],[[100,100],[25,75]]]
    means = [[[sum(cube[c,rho,lr])/2 for lr in selected_lrs] for rho in selected_rhos] for c in selected_cs]
    assert means == expected
    per_instance_did = [[(cube[c,selected_rhos[1],selected_lrs[1]][i]-cube[c,selected_rhos[1],selected_lrs[0]][i])-
                         (cube[c,selected_rhos[0],selected_lrs[1]][i]-cube[c,selected_rhos[0],selected_lrs[0]][i])
                         for i in (0,1)] for c in selected_cs]
    assert per_instance_did == [[-50,-50],[50,50]]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.4), sharey=True)
    fig.subplots_adjust(left=.12, right=.975, bottom=.30, top=.70, wspace=.24)
    fig.suptitle('rho 与学习率的交互会随 C 改变', fontsize=22, fontweight='bold', y=.97)
    fig.text(.5,.85,'Ring：两个数据实例的平均 Top-K 恢复率', fontsize=15, ha='center')
    for ci, (ax,c) in enumerate(zip(axes,selected_cs)):
        for ri,(rho,color,marker,ls) in enumerate(zip(selected_rhos,[BLUE,ORANGE],['o','s'],['-','--'])):
            xx = [math.log10(x) for x in selected_lrs]
            yy = means[ci][ri]
            ax.plot(xx,yy,color=color,marker=marker,linestyle=ls,markersize=8,linewidth=2.5,label=f'rho = {rho:g}')
            for x,y in zip(xx,yy):
                offset = 10
                ax.annotate(f'{y:.0f}%',(x,y),xytext=(0,offset),textcoords='offset points',ha='center',
                            fontsize=16,color=color,fontweight='bold')
        ax.set_xlim(-3.07,-2.43)
        ax.set_ylim(-8,123)
        ax.set_xticks([-3,-2.5],['-3','-2.5'])
        ax.set_yticks([0,25,50,75,100],['0%','25%','50%','75%','100%'])
        ax.tick_params(axis='both',labelsize=15)
        ax.set_title(f'C = {c:.4g}', fontsize=17, pad=13)
        ax.grid(axis='y',color='#DCE2E8',linewidth=.8)
        ax.set_axisbelow(True)
        for edge in ('top','right'):ax.spines[edge].set_visible(False)
        for edge in ('bottom','left'):ax.spines[edge].set_color('#A7B2BB')
    axes[0].set_ylabel('Top-K 恢复率（Recall@2）',fontsize=16,labelpad=8)
    fig.supxlabel(r'$\log_{10}$(学习率)', fontsize=16, y=.19)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.065),ncol=2,frameon=False,fontsize=15)
    fig.text(.5,.018,'学习率：0.001 → 0.003162；点为实测值，连线仅辅助阅读',ha='center',fontsize=12.5,color='#475569')
    interaction_path = OUT / '09_topk_three_way_interaction.png'
    fig.savefig(interaction_path,facecolor='white')
    plt.close(fig)
    assert sha(STUDY/'completion.json')==completion_before
    assert all(sha(STUDY/path)==digest for path,digest in result_hashes.items())
    print(json.dumps({'verified_rows':536,'new_trainings':0,'C_plane_counts':counts,
                      'high_C_overlap':1,'three_way_means':means,'per_instance_interaction_pp':per_instance_did,
                      'outputs':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in (plane_path,interaction_path)},
                      'script_sha256':sha(Path(__file__))},ensure_ascii=False))

if __name__=='__main__':main()
