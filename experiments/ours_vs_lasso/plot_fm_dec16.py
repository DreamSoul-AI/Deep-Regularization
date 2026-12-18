"""Plot only verified endpoint tables, without loading model code."""
from pathlib import Path
import json
import hashlib
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/ours-vs-lasso/generative-20261216'
BASE=ROOT/'results/studies'
FSB=['xor','ring','ring+xor','ring+xor+sum']
LOCAL=['linear','additive','triple','mixed','switch','proxy','teacher','products']
FONT='C:/Windows/Fonts/msyh.ttc'
BOLD='C:/Windows/Fonts/msyhbd.ttc'
INK='#12273b'
MUTED='#465d70'
TEAL='#046865'
NOTE='#09558a'


def load(name):
    folder=BASE/('fm_'+name+'_20261216')
    p=folder/'endpoints.csv'
    receipt=json.loads((folder/'verified.json').read_bytes())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==receipt['files'][p.name]
    with p.open(encoding='utf8') as stream:
        rows=list(csv.DictReader(stream))
    return {(r['task'],r['seed'],r['arm']):100*float(r['recall']) for r in rows}


def mean(data,task,arm):
    vals=[val for (t,_,a),val in data.items() if t==task and a==arm]
    assert len(vals)==(4 if task in FSB else 2)
    return np.mean(vals)


def label(x,y,s,size=11,color=INK,bold=False,align='left'):
    ax.text(x,y,s,fontproperties=FontProperties(fname=BOLD if bold else FONT,size=size),
            va='center',ha=align,color=color)


def cell(x,y,width,value,delta=False,em=False):
    shade=difference(min(1,max(0,.5+value/80))) if delta else absolute(value/100)
    ink='white' if ((delta and abs(value)>=26) or (not delta and value>=72)) else INK
    ax.add_patch(Rectangle((x-width/2+.018,y-.206),width-.036,.412,color=shade,linewidth=0))
    val=f'{value:+.1f}' if delta and abs(value)>.001 else f'{value:.1f}'
    label(x,y,val,10.7,ink,em,'center')


if __name__=='__main__':
    grid=load('synthetic_grid')
    warm=load('warm_mechanisms')
    for key,val in load('y_remaining').items():
        if key[2]=='Release-2000':
            continue
        assert warm.setdefault(key,val)==val
    assert len(warm)==128 and len(grid)==128
    absolute=LinearSegmentedColormap.from_list('score',['#f0f5f7','#cdebe5','#69bfb1','#228576','#055452'])
    difference=LinearSegmentedColormap.from_list('change',['#962d14','#f7b492','#f1f4f6','#75c4b9','#005e59'])
    fig=plt.figure(figsize=(15.7,9.5),facecolor='white')
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,15.7),ylim=(9.5,0))
    ax.axis('off')
    label(.32,.37,'同一套 MLP 在不同生成机制下能找回多少真特征？',19,INK,True)
    label(15.35,.37,'开发实验   /   2026.12.16',10,MUTED,False,'right')
    ax.plot([.32,15.35],[.72,.72],color='#b4c6cf',lw=.8)
    ax.plot([7.28,7.28],[1.02,8.7],color='#d4e0e6',lw=.85)
    label(.32,1.05,'A   建模目标 × 正则方法',14,TEAL,True)
    label(.32,1.43,'平均 Recall@K（%）    深色表示召回率高',10.7,MUTED)
    left=['FM-PQI','FM-L1','Direct-PQI','Direct-L1']
    x0=2.84
    for j,m in enumerate(left):
        label(x0+j*1.17,1.88,m,10,INK,True,'center')
    label(.32,1.88,'任务',10,MUTED,True)
    names=['XOR','Ring','Ring + XOR','Ring + XOR + Sum','FSB 均值','线性','加性','三阶交互','混合','切换','代理变量','教师网络','多组乘积','本地均值']
    for i,t in enumerate(FSB+[None]+LOCAL+[None]):
        y=2.34+i*.453+.14*(i>=5)
        label(.32,y,names[i],10.4,INK if t else TEAL,not t)
        for j,m in enumerate(left):
            value=mean(grid,t,m) if t else np.mean([mean(grid,a,m) for a in (FSB if i==4 else LOCAL)])
            cell(x0+1.17*j,y,1.17,value,False,not t)
    label(7.62,1.05,'B   Y 预热与 ADMM 启动时机',14,TEAL,True)
    label(7.62,1.43,'首行是原版 Recall@K（%），下方为相对原版的变化（百分点）',10.7,MUTED)
    x1=10.67
    for j,m in enumerate(['XOR','Ring','双规则','三规则','均值']):
        label(x1+j*1.04,1.88,m,10,INK,True,'center')
    label(7.62,1.88,'配方',10,MUTED,True)
    ordered=['Standard','Delayed-clean','Early-masked','Early-clean','Freeze-first','Freeze-trunk','Noisy-X','Joint-XY']
    labels=['原版','预热不遮列','立即 ADMM，保留遮列','立即 ADMM，不遮列','预热冻结首层','预热冻结四个隐藏层','预热时给 X 加噪声','带噪 X 并联合重建']
    for i,m in enumerate(ordered):
        y=2.34+.49*i+.09*(i>0)+.12*(i>=4)
        label(7.62,y,labels[i],10.3,INK if i else TEAL,i==0)
        row=np.array([mean(warm,t,m) for t in FSB])
        if not i:
            ref=row.copy()
        else:
            row=row-ref
        for j,v in enumerate([*row,row.mean()]):
            cell(x1+1.04*j,y,1.04,v,i>0,j==4 or i==0)
    label(7.62,6.52,'下降',10,'#962d14',True)
    label(8.26,6.52,'持平',10,MUTED)
    label(8.9,6.52,'提高',10,TEAL,True)
    label(7.62,6.96,'提前解除遮列仅完成 15 对，另表报告。图内各行均含完整配对。',10.4,MUTED)
    label(7.62,7.42,'如何读图',11.2,NOTE,True)
    label(7.62,7.82,'双规则为 Ring + XOR，三规则再加 Sum。只比较相同数据和初始化。',10.4,MUTED)
    label(7.62,8.17,'原版 Y 预热 3000 步，整列 dropout 50%，再做 6000 步 ADMM。',10.4,MUTED)
    label(7.62,8.52,'右侧各组 Y 总更新固定为 9000 步。立即启动组的稀疏更新次数更多。',10.4,MUTED)
    ax.plot([.32,15.35],[8.85,8.85],color='#b4c6cf',lw=.8)
    label(.32,9.14,'256 维  /  512 个带标签样本  /  单次模型初始化  /  FSB 每项 4 份数据，本地每项 2 份  /  仅按最后一步的 Top-K 评价',10.6,MUTED)
    OUT.mkdir(exist_ok=True,parents=True)
    fig.savefig(OUT/'mechanisms.png',dpi=135)
    plt.close(fig)
