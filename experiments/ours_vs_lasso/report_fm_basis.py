"""Recompute all endpoint ranks, hits and comparisons from archived arrays."""
import csv
import math
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    from experiments.ours_vs_lasso import fm_warmup_local as offline_guard

import numpy as np
from experiments.ours_vs_lasso import fm_basis_cont as run

b, cm, out = run.b, run.cm, run.DEST
NAMES = {"fm":"原空间基", "power":"偶次幂", "soft":"平滑阶跃"}


def draw(rows, winner, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.family":["DejaVu Sans","Microsoft YaHei"], "pdf.fonttype":42})
    fig = plt.figure(figsize=(9.4, 5.15), facecolor="white")
    ax = fig.add_axes([0,0,1,1], xlim=(0,12), ylim=(0,10))
    ax.set_axis_off()
    ink, muted, plus, minus = "#163046", "#526579", "#007A67", "#B74321"
    def text(x,y,label,color=ink,size=11,weight="normal",align="center"):
        ax.text(x,y,label,ha=align,va="center",color=color,fontsize=size,fontweight=weight)
    def box(x,y,color,width=.78,height=.51):
        ax.add_patch(FancyBboxPatch((x-width/2,y-height/2),width,height,
                    boxstyle="round,pad=0,rounding_size=0.075", fc=color, ec="none"))
    base, alt = scores["fm"], scores[winner]
    text(.52,9.25,"同一批新数据上，哪些真特征进了 Top-6？",ink,16,"bold","left")
    text(.55,8.56,f'512 列  /  每组 705 行训练样本  /  固定终点    ·    原版 {base["hits"]}/48    →    {NAMES[winner]} {alt["hits"]}/48',
         muted,10,align="left")
    xs = [2.42,3.32,4.64,5.54,6.86,7.76]
    for x,h in zip([1.06,2.87,5.09,7.31,8.98,10.1,11.15],["种子","Ring","XOR","Sum","原版",NAMES[winner],"变化"]):
        text(x,7.7,h,muted,10,"bold")
    ax.plot([.52,11.54],[7.34]*2,color="#CAD6DE",lw=.85)
    cells = {(0,0):("#E8EDF1","","都遗漏"),(1,1):("#38628A","","都选中"),
             (0,1):(plus,"+","新增"),(1,0):(minus,"−","丢失")}
    subsets = {(r["seed"],r["arm"]):set(map(int,r["columns"].split())) & set(range(6))
               for r in rows if r["group"]=="confirm"}
    for j,seed in enumerate(b.NEW):
        y = 6.86 - .708*j
        old, new = subsets[seed,"fm"], subsets[seed,winner]
        text(1.06,y,str(seed),muted,10)
        for k,x in enumerate(xs):
            fill, sign, _ = cells[int(k in old),int(k in new)]
            box(x,y,fill)
            text(x,y,sign,"white",12,"bold")
        diff = len(new) - len(old)
        text(8.98,y,str(len(old)),muted)
        text(10.1,y,str(len(new)),ink,11,"bold")
        text(11.15,y,f"{diff:+}" if diff else "0",plus if diff>0 else minus if diff<0 else muted,11,"bold")
    ax.plot([.52,11.54],[1.41]*2,color="#CAD6DE",lw=.85)
    for x,key in zip([.78,2.8,4.64,6.36],[(1,1),(0,1),(1,0),(0,0)]):
        fill, sign, label = cells[key]
        box(x,.77,fill,.4,.4)
        text(x,.77,sign,"white",10,"bold")
        text(x+.32,.77,label,muted,10,align="left")
    text(11.54,.77,"每格对应一个真实特征",muted,9,align="right")
    fig.savefig(out/"paired.png",dpi=185)
    fig.savefig(out/"paired.pdf")
    plt.close(fig)


def compare(rows, name):
    group = [r for r in rows if r["arm"] == name]
    base = [r for r in rows if r["arm"] == "fm"]
    assert [r["seed"] for r in group] == [r["seed"] for r in base]
    hits = np.array([r["hits"] for r in group])
    delta = hits - np.array([r["hits"] for r in base])
    wins, ties, losses = (int((np.sign(delta) == i).sum()) for i in (1,0,-1))
    n = wins + losses
    p = min(1., 2*sum(math.comb(n, k) for k in range(min(wins, losses)+1))/2**n)
    return dict(hits=int(hits.sum()), total=6*len(group), pct=100*hits.mean()/6,
                gain=100*delta.mean()/6, wins=wins, ties=ties, losses=losses,
                full=int((hits == 6).sum()), parts=np.sum([r["parts"] for r in group],axis=0).tolist(),
                sign_p=p, by_seed=hits.tolist())


def verify():
    state = cm.read(out/"status.json")
    assert state["done"]
    run.prepare()
    assert cm.sha(out/"design.json") == state["design"] == (out/"run.lock").read_text()
    assert cm.read(out/"design.json") == b.design()
    assert state["continuation"] == cm.sha(Path(run.__file__)) == (out/"continuation.lock").read_text()
    b.check_files(state["files"])
    assert state["source"] == run.FIRST and state["source_status"] == run.SNAPSHOT
    assert cm.sha(out/"121321/power.npz") == run.POWER
    count, winner, rows, summary = 0, None, [], {}
    for group, seeds in [("dev",b.DEV), ("confirm", b.NEW)]:
        if group == "confirm" and winner is None:
            assert not (out/"confirm.json").exists()
            break
        methods = ["fm"] + (b.ARMS if group == "dev" else [winner])
        record = cm.read(out/f"{group}.json")
        ranks = cm.read(out/f"{group}_ranks.json")
        expected = []
        for seed in seeds:
            _, p = b.parent.sample(seed)
            for a in methods:
                key = f"{seed}/{a}"
                if group == "dev" and a == "fm":
                    path = b.parent.OUT/str(seed)/"step_7500.npz"
                else:
                    path = out/(key+".npz")
                    count += 1
                    assert cm.sha(path) == state["files"][key+".npz"]
                with np.load(path) as z:
                    scores = abs(z["gate"]) * z["norm"]
                assert np.isfinite(scores).all() and len(scores) == 512
                sort = sorted(range(512), key=lambda j: -float(scores[j]))
                assert scores[sort[5]] > scores[sort[6]]
                assert sort[:6] == ranks[key] == state["picks"][key]
                ids = p[sort[:6]].tolist()
                parts = [len(set(ids) & {i,i+1}) for i in (0,2,4)]
                expected.append(dict(seed=seed, arm=a, hits=sum(parts), original_ids=ids, parts=parts))
                rows.append(dict(group=group, seed=seed, arm=a, hits=sum(parts), recall=sum(parts)/6,
                                 ring=parts[0], xor=parts[1], sum_pair=parts[2], columns=" ".join(map(str,ids))))
        assert expected == record["rows"]
        summary[group] = {a:compare(expected,a) for a in methods}
        assert record["hits"] == {a:v["by_seed"] for a,v in summary[group].items()}
        if group == "dev":
            options = summary[group]
            eligible = [a for a in b.ARMS if options[a]["hits"] >= options["fm"]["hits"] + 2
                        and options[a]["wins"] > options[a]["losses"]]
            winner = max(eligible, key=lambda a: options[a]["hits"], default=None)
            assert winner == record["winner"] == state["dev"]
    assert count == state["fits"] == (24 if winner else 8)
    assert len(state["picks"]) == len(rows) == count+4
    assert len(list(out.rglob("*.npz"))) == count
    with (out/"paired.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cm.save(out/"verification.json", dict(summary=summary,winner=winner,fits=count,
            checked=len(rows),status=cm.sha(out/"status.json"),csv=cm.sha(out/"paired.csv"),
            source=cm.sha(Path(__file__))))
    print(summary)
    if winner:
        draw(rows, winner, summary["confirm"])


if __name__ == "__main__":
    verify()
