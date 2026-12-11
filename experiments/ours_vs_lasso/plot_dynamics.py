"""Draw archived training diagnostics and paired downstream score differences."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.lines import Line2D
import numpy as np

OUT = Path('docs/ours-vs-lasso/binary-main/admm-dynamics')
font = next((n for n in ['Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei']
             if n in fm.get_font_names()),None)
if not font:
    raise RuntimeError('Install a Simplified Chinese font before redrawing.')
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'none',
                     'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,
                     'ytick.major.size':0,'xtick.color':'#495a6e','ytick.color':'#495a6e'})
ink,muted,red,green,blue = '#142840','#485e72','#b94532','#047868','#415aab'
cases = [('dorothea-full-c1',red,'800 行，原始 C'),('dorothea-full-c0.25',green,'800 行，0.25 倍 C'),
         ('dorothea-c1',blue,'600 行，原始 C')]


def trace(name):
    return json.loads((OUT/f'{name}.json').read_bytes())['trace']


def median(arr,n=8):
    return np.array([np.median(arr[max(i-n+1,0):i+1]) for i in range(len(arr))])


def draw():
    fig,axes = plt.subplots(2,2,figsize=(12.8,8.1))
    fig.subplots_adjust(left=.075,right=.966,bottom=.125,top=.78,wspace=.205,hspace=.51)
    fig.text(.055,.933,'DOROTHEA  |  训练样本数和正则强度如何影响选列',color=ink,fontsize=18,weight='bold')
    fig.text(.055,.883,'三条轨迹都使用批量 16、同一选择器种子和 6,000 步 ADMM。全量两条轨迹共享同一个预热终点。',color=muted,fontsize=11)
    handles = [Line2D([],[],color=c,lw=2.6,label=l) for _,c,l in cases]
    fig.legend(handles=handles,ncol=3,loc='upper left',bbox_to_anchor=(.054,.862),frameon=False,
               handlelength=2.6,columnspacing=3.0,borderaxespad=0,fontsize=10.5)
    titles = ['A    辅助变量 Z 中非零的列数','B    最大特征分数  A × |g|',
              'C    排名前 10 的列有多稳定','D    入选的 50,000 列有多稳定']
    for i,ax in enumerate(axes.flat):
        ax.set_title(titles[i],loc='left',pad=10,color=ink,fontsize=12,weight='bold')
        ax.set_xlim(0,6000)
        ax.set_xticks([0,1024,2048,3072,4096,4992,6000],['0','1,024','2,048','3,072','4,096','4,992','6,000'])
        ax.axvline(1024,lw=1.15,color='#8596a8',ls=(0,(3,3)),zorder=0)
        ax.grid(axis='y',color='#dce4ec',lw=.7)
        ax.tick_params(pad=6,labelsize=9)
        ax.set_axisbelow(True)
        if i==0:
            ax.set_yticks([0,np.log10(11),np.log10(101),np.log10(1001),np.log10(10001),np.log10(100001)],
                          ['0','10','100','1,000','10,000','100,000'])
            ax.set_ylim(-.15,5.25)
        if i==1:
            ax.set_yscale('log')
            ax.set_yticks([.01,.1,1,10,100],['0.01','0.1','1','10','100'])
            ax.tick_params(axis='y',which='minor',length=0)
            ax.set_ylim(.005,125)
        if i>=2:
            ax.set_ylim(-1.04,1.07)
            ax.set_yticks([-1,-.5,0,.5,1])
            ax.axhline(0,color='#9aaabe',lw=.9)
            ax.set_xlabel('ADMM 训练步数',color=muted,labelpad=7)
        for name,color,_ in reversed(cases):
            rows = trace(name)
            if i>=2:
                rows = [r for r in rows if r['overlap'] is not None]
            x = [r['step'] for r in rows]
            if i==0:
                y = np.log10(1+np.asarray([r['active'] for r in rows]))
            elif i==1:
                y = [r['peak'] for r in rows]
            else:
                y = median([r['head_overlap' if i==2 else 'overlap'] for r in rows])
            ax.plot(x,y,color=color,lw=1.9,alpha=.97)
            if i<=1:
                ax.scatter([1024],[y[x.index(1024)]],s=33,fc=color,ec='white',zorder=4,lw=1)
    fig.text(.055,.043,'虚线标记第 1,024 步。A 对列数加一后取对数，B 用对数轴。C、D 比较与 256 步前的集合重合度，扣除随机期望后取近 8 次更新的中位数。',color=muted,fontsize=9.1)
    fig.text(.055,.016,'稳定性为 1 表示入选列完全相同，0 对应随机重合水平。负值表示重合度低于随机期望。图中只使用训练轨迹。',color=muted,fontsize=9.1)
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'dorothea-paths.{ext}',dpi=166,facecolor='white')
    plt.close(fig)


def xor_example():
    paths = json.loads((OUT/'summary.json').read_bytes())['paths']
    fig,axes = plt.subplots(1,2,figsize=(12.5,5.0))
    fig.subplots_adjust(left=.075,right=.96,bottom=.23,top=.70,wspace=.21)
    fig.text(.05,.90,'512 维 XOR  |  前两列已经稳定，却都选错了',fontsize=18,color=ink,weight='bold')
    fig.text(.05,.81,'两批新数据使用相同的 0.25 倍正则。虚线标记只按排名判断的停止时点，圆点表示存档时点的实际恢复率。',fontsize=10.6,color=muted)
    for ax,seed,color in zip(axes,[31415,92653],[blue,green]):
        label = f'xor-512-{seed}-c0.25'
        path = paths[label]
        stop = path['stops']['rank']
        r = next(r for r in trace(label) if r['step']==stop)
        x = sorted(map(int,path['curve']))
        y = [path['curve'][str(i)] for i in x]
        ax.axvline(stop,color=red,ls='--',lw=1.6)
        ax.plot(x,y,marker='o',ms=6,markeredgecolor='white',lw=2.1,color=color)
        ax.set_title(f'数据种子 {seed}',fontsize=12,loc='left',color=ink,weight='bold',pad=10)
        ax.set_xlim(0,6120)
        ax.set_ylim(-.08,1.08)
        ax.set_xticks([0,1024,2048,3072,4096,4992,6000],['0','1,024','2,048','3,072','4,096','4,992','6,000'])
        ax.set_yticks([0,.5,1],['0 / 2','1 / 2','2 / 2'])
        ax.tick_params(pad=5,labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dce4ec',lw=.7)
        ax.set_xlabel('ADMM 训练步数',labelpad=8,color=muted)
        ax.text(stop-110,.74,f'{stop:,} 步',ha='right',color=red,fontsize=10.5,weight='bold')
        ax.text(3500,.42,'相对对偶残差',color=muted,fontsize=10)
        ax.text(3500,.26,f"停止时为 {r['rel_dual']:.3f}，高于 0.10",color=ink,fontsize=10)
    fig.text(.05,.061,'纵轴为选中的真特征数。线段只连接相邻观测点。加入残差条件后，两次均继续到 6,000 步并找齐两列。',color=muted,fontsize=9.6)
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'xor-stopping.{ext}',dpi=144,facecolor='white')
    plt.close(fig)


def compare_datasets():
    """Show all full-data traces at both preset penalties, with matched RF differences."""
    paths = json.loads((OUT/'summary.json').read_bytes())['paths']
    datasets = ['madelon','gisette','arcene','dexter','dorothea']
    colors = [(1,blue,'原始 C'),(.25,green,'0.25 倍 C')]
    fig,axes = plt.subplots(5,1,figsize=(12,7.6),sharex=True)
    fig.subplots_adjust(left=.195,right=.706,top=.778,bottom=.15,hspace=.18)
    fig.text(.04,.931,'五个数据集上，延长 ADMM 训练的收益有多大？',fontsize=18,weight='bold',color=ink)
    fig.text(.04,.878,'同一条轨迹对比 1,024 和 6,000 步。十组配对中各有五组升分和降分，最大改善来自 DOROTHEA。',fontsize=10.7,color=muted)
    fig.text(.04,.812,'数据集',weight='bold',fontsize=11,color=ink)
    fig.text(.195,.812,'选列稳定性',weight='bold',fontsize=11,color=ink)
    fig.text(.832,.84,'RF 分数变化',weight='bold',fontsize=11,ha='center',color=ink)
    for j,(_,color,legend) in enumerate(colors):
        fig.text(.778+.112*j,.803,legend,color=color,fontsize=10,ha='center',weight='bold')
        fig.add_artist(Line2D([.399+.134*j,.426+.134*j],[.821,.821],transform=fig.transFigure,lw=2.6,color=color))
        fig.text(.435+.134*j,.812,legend,fontsize=10,color=color)
    for ds,ax in zip(datasets,axes):
        center=(ax.get_position().y0+ax.get_position().y1)/2
        fig.text(.04,center+.012,ds.upper(),weight='bold',color=ink,fontsize=10.8,va='center')
        ax.set_ylim(-1.05,1.1)
        ax.set_xlim(0,6000)
        ax.set_yticks([-1,0,1],['−1','0','1'])
        ax.tick_params(pad=5,labelsize=8.5)
        ax.axhline(0,color='#a9b7c7',lw=.85,zorder=0)
        ax.axvline(1024,color='#8b9aae',lw=1,ls='--',zorder=0)
        ax.set_axisbelow(True)
        ax.grid(axis='x',lw=.55,color='#e0e6ed')
        for j,(fac,color,_) in enumerate(colors):
            name=f'{ds}-full-c{fac:g}'
            path=paths[name]
            assert path['kind']=='holdout'
            if not j:
                fig.text(.04,center-.019,f"{path['k']:,} / {path['dimension']:,} 列",fontsize=8.9,color=muted,va='center')
            rows=[r for r in trace(name) if r['overlap'] is not None]
            x=[r['step'] for r in rows]
            y=median([r['overlap'] for r in rows])
            ax.plot(x,y,color=color,lw=1.55)
            delta=path['scores']['6000']-path['scores']['1024']
            fig.text(.778+.112*j,center,f'{delta:+.5f}'.replace('-','−'),color=color,fontsize=11,
                     weight='bold' if abs(delta)>.01 else 'normal',ha='center',va='center')
    axes[-1].set_xticks([0,1024,2048,3072,4096,4992,6000],['0','1,024','2,048','3,072','4,096','4,992','6,000'])
    axes[-1].set_xlabel('ADMM 训练步数',fontsize=9.5,color=muted,labelpad=4)
    fig.text(.04,.049,'曲线比较与 256 步前的入选集合，扣除随机重合后取最近 8 次更新的中位数。1 表示完全重合，0 表示随机重合水平。',fontsize=9.1,color=muted)
    fig.text(.04,.021,'虚线标出第 1,024 步。右侧为官方留出集上 6,000 步减 1,024 步的分数，按三个随机森林种子取平均。每条轨迹只训练一次选择器。',fontsize=9.1,color=muted)
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'five-datasets.{ext}',dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    draw()
    xor_example()
    compare_datasets()
