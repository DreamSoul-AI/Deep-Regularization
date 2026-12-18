"""Show each independent dataset next to its paired controls. Uses verified endpoints only."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
import numpy as np

BASE=Path(__file__).resolve().parents[2]
RAW=BASE/'results/studies/fm_factors_20261216'
OUT=BASE/'docs/ours-vs-lasso/generative-20261216'
FONT=Path('C:/Windows/Fonts/msyh.ttc')
BOLD=Path('C:/Windows/Fonts/msyhbd.ttc')
INK='#172b40'
PALE='#56697c'
HUE=['#eff3f7','#cce8ed','#81c8cf','#238293','#084e65']


def panel(rows,dest):
    assert len(rows)==64
    fig=plt.figure(figsize=(12.5,8.5),facecolor='white')
    ax=fig.add_axes([0,0,1,1],xlim=(0,1250),ylim=(850,0))
    ax.set_axis_off()

    def text(x,y,s,size=11,bold=False,color=INK,align='left'):
        ax.text(x,y,s,ha=align,va='center',color=color,
                fontproperties=FontProperties(fname=str(BOLD if bold else FONT),size=size))
    def line(y):
        ax.plot([48,1200],[y,y],color='#dae4eb',lw=.9)
    text(48,45,'同一份数据，哪些条件能多找回真特征？',21,True)
    text(48,86,'256 维  /  每个任务 4 份独立数据  /  每格为找回的真列数  /  同一任务的同一列对应同一份数据',11,color=PALE)
    text(48,142,'M4    固定 Y，增加可用 X',14,True)
    text(48,184,'标签行数',10,True,PALE)
    text(190,184,'X 总行数',10,True,PALE)
    text(48,486,'M5    固定 512 行，比较建模目标与稀疏方法',14,True)
    text(48,527,'建模目标',10,True,PALE)
    text(190,527,'gate 惩罚',10,True,PALE)
    for x,task,k in [(340,'xor',2),(799,'ring+xor',4)]:
        text(x,142,('XOR' if k==2 else 'Ring + XOR')+f'   /   选 {k} 列',13,True)
        items=[r for r in rows if r['task']==task]
        ids=sorted({a['seed'] for a in items})
        assert len(ids)==4
        for y in (184,527):
            for i,key in enumerate(ids):
                text(x+36+i*72,y,str(key)[-2:],10,True,PALE,'center')
            text(x+350,y,'平均召回率',10,True,PALE,'center')
        def row(y,number,total,method,first,second):
            subset=[r for r in items if int(r['nY'])==number and int(r['nX'])==total and r['method']==method]
            assert len(subset)==4
            if k==2:
                text(48,y,first)
                text(190,y,second)
            for i,rec in enumerate(sorted(subset,key=lambda r:r['seed'])):
                assert ids[i]==rec['seed']
                index=round(4*float(rec['recall']))
                ax.add_patch(FancyBboxPatch((x+72*i+3,y-19),66,38,boxstyle='round,pad=0,rounding_size=4',
                                           lw=0,facecolor=HUE[index]))
                text(x+36+72*i,y,rec['hits'],11,True,'white' if index>=3 else INK,'center')
            score=np.mean([float(r['recall']) for r in subset])
            text(x+350,y,f'{score:.2%}',11,True,align='center')
        for j,(ny,nx) in enumerate([(64,64),(64,512),(64,4096),(512,512),(512,4096)]):
            row(222+j*45+(8 if j>=3 else 0),ny,nx,'FM-PQI',str(ny),f'{nx:,}')
        for j,method in enumerate(['FM-PQI','FM-L1','Direct-PQI','Direct-L1']):
            family,rule=method.split('-')
            row(564+j*45+(8 if j>=2 else 0),512,512,method,family,'ADMM–PQI' if rule=='PQI' else 'ADMM–L1')
    line(451)
    line(750)
    text(48,780,'列号为数据种子末两位，完整种子以 261216 开头。X 总行数包含有标签行。颜色越深，召回率越高。',10,color=PALE)
    text(48,811,'M4 固定 FM 与 ADMM–PQI。M5 复用 M4 的 512 / 512 结果，Direct 同样经过 X 预训练。',10,color=PALE)
    fig.savefig(dest.with_suffix('.png'),dpi=160,facecolor='white')
    fig.savefig(dest.with_suffix('.pdf'),facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    source=RAW/'endpoints.csv'
    verified=json.loads((RAW/'verified.json').read_bytes())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==verified['files'][source.name]
    with source.open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    assert all(r['tie']=='False' for r in rows)
    panel(rows,OUT/'paired')
