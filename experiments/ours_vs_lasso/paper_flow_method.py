"""Draw the Flow method overview from analytic paths and a six-feature example.

Run this file to refresh the vector PDF and the editable SVG and PNG previews.
All values are schematic. No experimental data, fits or checkpoints are read.
"""
from pathlib import Path
import shutil
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, PathPatch, Polygon
from matplotlib.path import Path as Curve
from matplotlib.colors import to_rgb


def draw(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    W, H = 1240, 526
    # Drawing units are twice the size of the vector canvas in points.
    style = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
             "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
             "svg.fonttype": "none", "svg.hashsalt": "feature-selection-flow",
             "pdf.compression": 8, "text.usetex": False, "axes.unicode_minus": True}
    with mpl.rc_context(style):
        fig = plt.figure(figsize=(W/144, H/144), facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0,W), ylim=(H,0))
        ax.set_axis_off()
        ink = "#142E40"
        slate = "#485D70"
        grey = "#8BA0AF"
        faint = "#D1DCE2"
        teal = "#007E78"
        dark = "#006860"
        violet = "#45549D"
        pale = "#EDF1FA"
        blue = "#2863AE"
        red = "#CD4F29"
        noise = "#BCC8D2"
        white = "#FFFFFF"

        def mix(a, b, u):
            return (1-u)*np.array(to_rgb(a)) + u*np.array(to_rgb(b))

        def text(x,y,s,size=21,color=ink,ha="center",bold=False,z=10):
            return ax.text(x,y,s,fontsize=size/2,color=color,ha=ha,va="center",
                           weight=("bold" if bold else "normal"), zorder=z)
        def line(x,y,x1,y1,color=slate,lw=1.65,alpha=1,ls="-",z=2):
            ax.plot([x,x1],[y,y1],lw=lw/2,color=color,alpha=alpha,
                    ls=ls,solid_capstyle="round",zorder=z)
        def dot(x,y,r,fc,ec="none",lw=1.5,z=4):
            ax.add_patch(Circle((x,y),r,facecolor=fc,edgecolor=ec,
                                linewidth=lw/2,zorder=z))
        def rect(x,y,w,h,c,z=3):
            ax.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor="none",zorder=z))
        def head(x0,y0,x,y,c,d=10,z=6):
            a=np.arctan2(y-y0,x-x0)
            dx,dy=d*np.cos(a),d*np.sin(a)
            ax.add_patch(Polygon([(x,y),(x-dx+dy*.42,y-dy-dx*.42),
                                (x-dx-dy*.42,y-dy+dx*.42)],closed=True,
                                color=c,lw=0,zorder=z))
        def arrow(x,y,x1,y1,c=slate,lw=2,d=10,z=5):
            l=np.hypot(x1-x,y1-y)
            line(x,y,x1+(x-x1)*d*.63/l,y1+(y-y1)*d*.63/l,c,lw,z=z)
            head(x,y,x1,y1,c,d,z)
        def path(points,c=slate,lw=2,dash=False,end=False,z=2,alpha=1):
            codes=[Curve.MOVETO]+[Curve.CURVE4]*(len(points)-1)
            patch=PathPatch(Curve(points,codes),lw=lw/2,facecolor="none",
                            linestyle=(0,(3.2,2.3)) if dash else "-",
                            edgecolor=c,capstyle="round",zorder=z,alpha=alpha)
            ax.add_patch(patch)
            if end:
                head(*points[-2],*points[-1],c,11,z+1)

        def neural(xs,y,height,r,rows):
            pos=[[(x,yy) for yy in np.linspace(y-height*k/2,y+height*k/2,n)]
                 for x,k,n in zip(xs,[1,.8,.8,1],rows)]
            for l1,l2 in zip(pos[:-1],pos[1:]):
                for i,(x0,y0) in enumerate(l1):
                    for j,(x1,y1) in enumerate(l2):
                        line(x0,y0,x1,y1,violet,1.6,.53 if abs(i-j)<=1 else .21,z=2)
            for col in pos:
                for x0,y0 in col:
                    dot(x0,y0,r,pale,violet,2.2,5)
            return pos

        def label(x,key,title):
            text(x,19,key,25,teal,"left",True)
            text(x+45,19,title,25,ink,"left",True)
        label(3,"(a)","Input pretraining")
        label(399,"(b)","Conditional label denoising")
        label(901,"(c)","Sparse selection")
        line(379,5,379,206,faint,1.5)
        line(879,5,879,H-9,faint,1.5)
        # Pretraining and the supervised network use the same six input rows.
        rng=np.random.default_rng(21)
        X=np.array([[.35,-.1,.7,-.9,-.6,.4,.1,-.3],
                    [.92,.63,-.25,-.45,.64,-.95,.25,.53],
                    [-.6,.3,.85,-.1,-.42,.86,-.37,-.65],
                    [.34,-.63,-.12,.03,-.76,-.45,.2,.56],
                    [-.6,.07,.92,.24,-.42,.5,-.35,.86],
                    [.85,.7,-.48,.35,.25,-.52,-.86,.1]])
        Xt=.45*X+.55*rng.normal(size=X.shape)
        def row(x,y,vals,step,height,shade,space=1.2):
            for j,v in enumerate(vals):
                rect(x+j*step,y-height/2,step-space,height,
                     mix("#F0F4F6",shade,np.clip(.51+.52*v,.035,1)))
        for i in range(6):
            row(6,84+14*i,Xt[i],10.4,12.5,slate)
            row(276,84+14*i,X[i],10.4,12.5,teal)
        text(47,55,r"$X_t$",27)
        text(317,55,r"$\widehat X$",27)
        text(181,55,r"$g_j=1$",23,violet)
        arrow(95,119,117,119)
        small=neural([132,165,198,231],119,78,6,[4,3,3,4])
        arrow(245,119,268,119)
        text(47,184,"Corrupted",19,slate)
        text(317,184,"Estimate",19,slate)

        # Sampled straight conditional paths for a balanced binary example.
        # The slice is shared by the drawn rows for clarity.
        x0,x1=426,782
        t=.33
        xt=x0+(x1-x0)*t
        yc=122
        dy=47
        eps=np.array([-1.48,-1.17,-.85,-.65,-.46,-.28,-.12,.02,.18,.31,.47,.68,.88,1.16,1.38])
        paths=[]
        for s,col in [(1,blue),(-1,red)]:
            for idx,v in enumerate(eps):
                y0=yc-dy*(v+.046*s)
                y1=yc-s*dy
                paths.append((y0,y1,s,col))
                line(x0,y0,x1,y1,col,1.6,.38)
        for y0,y1,s,c in paths:
            dot(x0,y0,2.9,"#708597")
        for y0,y1,s,c in (paths[4],paths[-5]):
            line(x0,y0,x1,y1,c,2.5,.96,z=3)
        line(xt,61,xt,207,ink,1.5,ls=(0,(2,2)),z=4)
        for y0,y1,s,c in paths:
            dot(xt,(1-t)*y0+t*y1,3.25,c,white,.55,5)
        for s,col in [(1,blue),(-1,red)]:
            dot(x1,yc-s*dy,7,col,white,1.3,7)
            text(813,yc-s*dy,r"$+1$" if s==1 else r"$-1$",24,col)
        text(401,122,r"$\epsilon$",27,slate)
        text(xt,46,r"$Y_t$",25,ink)
        text(813,122,r"$Y$",25,ink)
        text(x0,221,r"$t=0$",22,slate)
        text(x1,221,r"$t=1$",22,slate)
        text(495,221,"Noise",19,slate)
        text(694,221,"Label",19,slate)
        line(426,204,xt-6,204,grey,1.5)
        arrow(xt+6,204,782,204,grey,1.6,8)
        arrow(xt,205,xt,318,ink,2.4,12)
        text(xt+13,264,r"$Y_t,\ t$",23,ink,"left")

        # The same learned backbone is reused with a different head.
        path([(182,163),(182,246),(310,237),(402,246),
              (473,253),(486,270),(486,326)],violet,2.25,True,True)
        text(302,212,"Transfer weights",19.5,violet,bold=True)
        text(86,283,"Features",22,ink,bold=True)
        text(237,283,r"$\phi_j\ (8\times4)$",23)
        text(371,283,r"Gates $g_j$",22,ink,bold=True)
        text(626,499,"Shared backbone",21,violet,bold=True)
        large=neural([543,597,651,705],398,131,8.5,[5,4,4,5])
        yrows=np.arange(6)*33+321
        strengths=[.20,.82,.13,.29,.72,.17]
        selected=[1,4]
        for i,y in enumerate(yrows):
            active=i in selected
            c=teal if active else "#758EA1"
            text(18,y,fr"$x_{i+1}$",23,dark if active else slate)
            row(39,y,X[i],13,21,teal if active else "#758EA1")
            arrow(152,y,185,y,grey,1.7,8)
            # Each tile shows the actual 4 x 8 time-by-space tensor product
            # of one illustrative sample, on a diverging color scale.
            x=X[i,0]
            f=np.r_[x,np.exp(-((x-np.array([-2.5,-1.5,-.65,0,.65,1.5,2.5]))**2)/.65)]
            v=np.exp(-(t-np.linspace(0,1,4))**2/.10)
            for (ii,jj),val in np.ndenumerate(np.outer(v,f)):
                rect(197+jj*10.2,y-12.5+ii*6.35,9.1,5.4,
                    mix("#DFE8EE",c if val>=0 else "#AC658A",min(1,abs(val)**.51)))
            line(284,y,351,y,c,1.85)
            # Dial angle is illustrative, not an inference from a trained gate.
            dot(371,y,12,white,c,2.3,6)
            theta=np.pi*(.75+1.5*strengths[i])
            line(371,y,371+8*np.cos(theta),y+8*np.sin(theta),c,3.4,z=7)
            dot(371,y,3.1,c,z=8)
            for j,(xx,yy) in enumerate(large[0]):
                path([(383,y),(460,y),(471,yy),(xx,yy)],c,
                     2.55 if active else 1.45,z=3 if active else 1,alpha=.62 if active else .28)
        for xx,yy in large[-1]:
            line(xx,yy,759,398,violet,1.9,.76)
        dot(761,398,8.5,ink,ink,1.2)
        arrow(772,398,816,398,ink,2.3,11)
        text(839,397,r"$\widehat{Y}$",31,ink)
        text(806,354,"Prediction",19,slate)
        # Sparse copy: chose A_j and C/rho so the two colored coordinates
        # survive the first update. Ranking below uses the actual g, not z.
        g=np.array(strengths)
        norm=np.array([.6,1.10,.88,.70,1.06,.52])
        cutoff=.32
        h=np.maximum(g-cutoff/norm,0)
        b=cutoff*h.sum()/np.linalg.norm(h)**3
        tau=max(root.real for root in np.roots([1,0,-1,-b]) if abs(root.imag)<1e-9)
        z=tau*h
        text(1066,58,"ADMM + PQI",20,slate,bold=True)
        for base_x,vec,lab in [(905,g,r"$g+u$"),(1105,z,r"$z$")]:
            line(base_x-3,167,base_x+119,167,grey,1.4)
            for i,w in enumerate(vec):
                xj=base_x+8+i*20
                col=teal if i in selected else grey
                if w>0:
                    line(xj,167,xj,167-w*92,col,3)
                    dot(xj,167-w*92,5.6,col)
                else:
                    dot(xj,167,4.3,white,grey,1.6)
            text(base_x+58,191,lab,24,ink)
        arrow(1034,129,1091,129,ink,2.3,12)
        path([(1161,209),(1161,244),(963,244),(963,209)],slate,1.9,False,True)
        text(1063,219,"Dual update",18.5,slate)
        line(903,254,1224,254,faint,1.35)
        text(991,284,r"$s_j=|g_j|\,\|W_j\|_F$",24)
        text(1176,284,r"Top-$k$",22,dark,bold=True)
        score=g*norm
        idx=score.argsort()[::-1][:2]
        assert list(idx)==selected
        for i,y in enumerate(yrows):
            on=i in selected
            col=teal if on else grey
            text(924,y,fr"$x_{i+1}$",23,dark if on else slate)
            rect(952,y-6,score[i]/score.max()*135,12,col)
            if on:
                arrow(1097,y,1127,y,teal,1.9,9)
                row(1137,y,X[i],12,21,teal)
        line(949,307,949,499,slate,1.5)
        text(1184,404,r"$k=2$",21,dark)

        for ext in ["pdf","svg","png"]:
            meta={"Creator":"Flow", "CreationDate":None, "ModDate":None} if ext=="pdf" else (
                  {"Date":None,"Creator":"Flow"} if ext=="svg" else {"Software":"Flow"})
            fig.savefig(folder/("flow-method."+ext),dpi=320,metadata=meta)
        plt.close(fig)


if __name__=="__main__":
    paper=Path(__file__).resolve().parents[2]/"docs"/"ours-vs-lasso"/"paper"
    draw(paper/"assets")
    shutil.copyfile(paper/"assets"/"flow-method.pdf",paper/"icml2027"/"assets"/"flow-method.pdf")
