"""Recovery and missingness, shown only for frozen FSB groups."""
from io import BytesIO
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle


def plot(summary,labels):
    results={(r['d'],r['task'],r['method']):r for r in summary}
    font=Path('C:/Windows/Fonts/msyh.ttc')
    heavy=Path('C:/Windows/Fonts/msyhbd.ttc')
    fig=Figure(figsize=(12,12.3),dpi=135,facecolor='white')
    FigureCanvasAgg(fig)
    axis=fig.add_axes([0,0,1,1])
    axis.set_xlim(0,1200)
    axis.set_ylim(1230,0)
    axis.axis('off')
    ink='#152e43'
    muted='#486478'
    accent='#176b68'
    ramp=LinearSegmentedColormap.from_list('recall',['#f2f8f8','#bee3dc','#77c4bb','#26837e','#104958'])
    def label(x,y,text,size=12,color=ink,bold=False,align='left'):
        prop=FontProperties(fname=str(heavy if bold else font),size=size)
        axis.text(x,y,text,ha=align,va='center',color=color,fontproperties=prop)
    def box(x,y,w,h,color):
        axis.add_patch(Rectangle((x,y),w,h,facecolor=color,edgecolor='none'))
    label(50,40,'FSB    /    TOP-K FEATURE RECOVERY                                      2026-12-16',10,accent,True)
    label(48,88,'不同维度和任务下，能找回多少真特征？',23,ink,True)
    label(50,132,'单元格为逐折 Recall@K 的均值（%）。灰色只显示通过检查的折数，缺失结果不填零。',12,muted)
    for i in range(200):
        box(814+i*1.6,42,1.65,10,ramp(i/199))
    for i,t in enumerate(['0','25','50','75','100%']):
        label(815+i*79,27,t,9,muted,align='center')
    def panel(y,title,columns,methods,indices):
        label(50,y,title,15,ink,True)
        w=172
        left=290
        for j,title in enumerate(columns):
            label(left+w*(j+.5),y+41,title,10.4,muted,True,'center')
        for i,m in enumerate(methods):
            y0=y+64+i*49
            label(51,y0+23,labels[m],11.6,ink,m=='Flow')
            for j,(d,t) in enumerate(indices):
                r=results[d,t,m]
                x=left+w*j
                if r['accepted']==r['planned']:
                    val=r['matched_mean']*100
                    ambiguous=bool(r['ambiguous'])
                    title=(f"{100*r['matched_low']:.1f} – {100*r['matched_high']:.1f}" if ambiguous else f"{val:.2f}")
                    box(x,y0,w-4,45,'#ffefd2' if ambiguous else ramp(val/100))
                    label(x+w/2-2,y0+22,title,11.5,ink if ambiguous or val<60 else 'white',True,'center')
                else:
                    box(x,y0,w-4,45,'#e8ebef')
                    label(x+w/2-2,y0+22,f"{r['accepted']}/{r['planned']} 折",10.5,'#667383',False,'center')
    main=['Flow','MM-S','MarkerMap','MM-U','GlobalGate','ConcreteVAE']
    panel(193,'01    各维度的四项任务合计，每列 24 折',
          ['128 维','256 维','512 维','1,024 维','2,048 维'],main,[(d,'all') for d in (128,256,512,1024,2048)])
    sub=['Flow','CGDFS','CAE-linear',*main[1:]]
    panel(602,'02    128 维的逐任务对照，每项任务 6 折',
          ['XOR','Ring','Ring + XOR','Ring + XOR + Sum','全部 24 折'],sub,
          [(128,t) for t in ('xor','ring','ring+xor','ring+xor+sum','all')])
    box(50,1082,1100,1,'#cad9de')
    label(50,1112,'四个任务的 K 依次为 2、2、4、6。遇到影响命中数的并列，浅黄色显示最低与最高可能召回。',11,muted)
    label(50,1150,'Flow 取自归档结果。CAE 和 CGDFS 仅评估了 128 维。监督版 MarkerMap 是不含重构项的选列对照。',11,muted)
    label(50,1188,'每项任务的六折来自同一份生成数据。折间标准差与具体选列见配套表格。',11,muted)
    out=BytesIO()
    fig.savefig(out,format='png',dpi=135)
    return out.getvalue()
