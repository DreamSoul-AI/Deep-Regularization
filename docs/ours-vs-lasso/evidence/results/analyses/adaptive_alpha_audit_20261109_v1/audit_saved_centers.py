"""Read-only saved-center analysis. No training, mutable study writes or retries."""
from pathlib import Path
from collections import Counter
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction
import hashlib
import json
import sys

import numpy as np
from scipy.optimize import minimize_scalar, brentq
import torch

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
STUDY = REPO/"results/studies/adaptive_alpha_20261108_v1"
EXPECTED = "e2fe89180563335bd6a85df8cb5a27801a420f1f255bdde6ffc4bbd8ebedbf65"
sys.path.insert(0, str(STUDY/"source_snapshot/src"))
from deep_regularization.solvers import canonical_signed_ratio_prox


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def authenticate():
    assert sha(STUDY/"freeze.json") == EXPECTED
    for name, digest in read(STUDY/"freeze.json")["files"].items():
        assert sha(STUDY/name) == digest, name
    completion = read(STUDY/"completion.json")
    assert completion["freeze_sha256"] == EXPECTED
    for name, digest in completion["files"].items():
        assert sha(STUDY/name) == digest, name
    return sha(STUDY/"completion.json")


def exclusion_certificate(v, maximum_support=8):
    """Directed decimal bounds for the two-witness exclusion inequality.

    Exact binary inputs; sums/squares checked against rational arithmetic.
    Decimal sqrt is correctly rounded; adjacent decimals enclose each root.
    """
    a = sorted(map(lambda x: Decimal.from_float(abs(float(x))), v), reverse=True)
    with localcontext() as ctx:
        ctx.prec = 80
        total = sum(a)
        energy = sum(x*x for x in a)
        small_energy = sum(x*x for x in a[:maximum_support])
        assert Fraction(total) == sum(Fraction(x) for x in a)
        assert Fraction(energy) == sum(Fraction(x)**2 for x in a)
        assert Fraction(small_energy) == sum(Fraction(x)**2 for x in a[:maximum_support])
        norm = energy.sqrt()
        norm_lo, norm_hi = norm.next_minus(), norm.next_plus()
        small_norm_hi = small_energy.sqrt().next_plus()
        sqrt_m_hi = Decimal(maximum_support).sqrt().next_plus()
        numerator = energy-a[0]*a[0]
        assert Fraction(numerator) == Fraction(energy)-Fraction(a[0])**2
        ctx.rounding = ROUND_CEILING
        ratio_hi = total/norm_lo
        denominator_hi = 2*(ratio_hi-1)
        small_bound_hi = a[1]*(a[0]+small_norm_hi)/2
        ctx.rounding = ROUND_FLOOR
        ratio_lo = total/norm_hi
        cross_lo = numerator/denominator_hi
        margin_lo = cross_lo-small_bound_hi
        passed = ratio_lo > sqrt_m_hi and margin_lo > 0
        return {"passed": passed, "excluded_supports": [2, maximum_support],
            "dense_ratio_lower": str(ratio_lo), "sqrt_m_upper": str(sqrt_m_hi),
            "dense_one_crossing_lower": str(cross_lo), "small_support_bound_upper": str(small_bound_hi),
            "margin_lower": str(margin_lo), "decimal_precision": 80}


def objective(z, a, alpha):
    r = np.linalg.norm(z)
    return .5*np.sum((z-a)**2)+alpha*(np.abs(z).sum()/r if r else 1.)


def dense_minus_one(a, alpha):
    """Independent full-support direction minimization, no quartic solver."""
    def difference(tau):
        gap = a-tau
        q = gap/np.linalg.norm(gap)
        radius = a@q
        return -.5*(radius*radius-a[0]*a[0])+alpha*(q.sum()-1)
    upper = np.nextafter(float(a[-1]), 0.)
    fit = minimize_scalar(difference, bounds=(0.,upper), method="bounded", options={"xatol": 1e-15})
    return min(difference(0.), difference(upper), float(fit.fun))


def representative(task, instance, row):
    v = torch.tensor(row["center"],dtype=torch.float32)
    a = np.sort(np.abs(v.double().numpy()))[::-1]
    lo, hi = row["alpha_selection"]["search_bracket"]
    initial = [lo,hi]
    calls = []
    def evaluate(alpha):
        z, d = canonical_signed_ratio_prox(v,alpha)
        item = {"alpha":float(alpha), "support":int((z.abs()>1e-7).sum()),
                "objective":d["objective"], "branch":d["branch"], "certified":d["certified"]}
        calls.append(item)
        assert d["certified"]
        return item
    assert evaluate(lo)["support"]==128 and evaluate(hi)["support"]==1
    for _ in range(24):
        mid=(lo+hi)/2
        count=evaluate(mid)["support"]
        assert count in (1,128)
        if count==128: lo=mid
        else: hi=mid
    # Independent direct-objective crossing in the original, wider bracket.
    reference=brentq(lambda alpha:dense_minus_one(a,alpha),initial[0],initial[1],xtol=1e-13)
    plot_points=[]
    for alpha in np.linspace(reference*.92,reference*1.08,33):
        item=evaluate(alpha)
        plot_points.append({**item,"dense_minus_one":dense_minus_one(a,alpha)})
    return {"task":task,"instance":instance,"epoch":row["epoch"]+1,"original_bracket":initial,
        "refined_bracket":[lo,hi],"independent_full_vs_one_crossing":reference,
        "crossing_minus_refined_midpoint":reference-(lo+hi)/2,
        "plot_points":plot_points,"solver_evaluations":calls}


def main():
    before=authenticate()
    traces=Counter(); certificates=[]; proposals=[]; representatives=[]
    for task in ("ring","xor"):
        for instance in (1,2):
            histories={arm:[json.loads(x) for x in (STUDY/"jobs"/f"{task}_i{instance}_{arm}/history.jsonl").read_text().splitlines()]
                       for arm in ("m_K","m_2K","m_4K")}
            reference=histories["m_K"]
            for arm, rows in histories.items():
                assert len(rows)==120
                for i,row in enumerate(rows):
                    assert row["center"]==reference[i]["center"]
                    selection=row["alpha_selection"]
                    assert selection["alpha"]==0 and selection["achieved_support"]==128
                    feasible=[e for e in selection["evaluations"] if e["support"]>=selection["support_target"]]
                    choice=min(feasible,key=lambda e:(e["support"]-selection["support_target"],e["alpha"]))
                    assert choice["alpha"]==0
                    traces.update(e["support"] for e in selection["evaluations"])
                    a=np.sort(np.abs(row["center"]))[::-1]; m=selection["support_target"]
                    tau=(a[m-1]+a[m])/2; gap=np.maximum(a-tau,0.); radius=(a@gap)/np.linalg.norm(gap)
                    alpha=tau*radius; z=radius*gap/np.linalg.norm(gap)
                    assert np.count_nonzero(z)==m
                    assert np.isclose(alpha,selection["evaluations"][1]["alpha"],rtol=1e-14,atol=1e-14)
                    one=np.zeros_like(a); one[0]=a[0]
                    excess=objective(z,a,alpha)-min(objective(a,a,alpha),objective(one,a,alpha))
                    assert excess>0
                    proposals.append({"task":task,"instance":instance,"epoch":i+1,"target":m,
                                      "alpha_gap":alpha,"objective_excess_over_feasible_witness":excess})
            for row in reference:
                cert=exclusion_certificate(row["center"])
                assert cert["passed"]
                certificates.append({"task":task,"instance":instance,"epoch":row["epoch"]+1,
                                     "center_sha256":hashlib.sha256(np.array(row["center"],dtype=np.float32).tobytes()).hexdigest(),**cert})
            for row in (reference[0],reference[-1]):
                representatives.append(representative(task,instance,row))
            print(task,instance,'checked',flush=True)
    assert authenticate()==before
    result={"study_root":str(STUDY),"freeze_sha256":EXPECTED,"completion_sha256":before,
            "kind":"saved centers only; no training or changes to frozen evidence",
            "unique_center_count":480,"adaptive_update_count":1440,"trace_evaluation_support_counts":dict(traces),
            "certificates":certificates,"proposal_checks":proposals,"representatives":representatives}
    (OUT/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(2,2,figsize=(11,7.2),layout="constrained")
    for ri,task in enumerate(("ring","xor")):
        r=next(r for r in representatives if r["task"]==task and r["instance"]==1 and r["epoch"]==120)
        p=r["plot_points"]; x=[v["alpha"] for v in p]
        axes[ri,0].plot(x,[v["support"] for v in p],"o",ms=4,label="Frozen solver evaluations")
        for m in (2,4,8): axes[ri,0].axhline(m,color="grey",ls=":",alpha=.6)
        axes[ri,0].set(yscale="log",yticks=[1,2,4,8,16,32,64,128],
            yticklabels=[1,2,4,8,16,32,64,128],ylabel="Nonzeros in auxiliary z",xlabel="alpha = C/rho",
            title=f"{task.upper()} instance 1, epoch 120")
        axes[ri,1].plot(x,[v["dense_minus_one"] for v in p],"o-",ms=3)
        axes[ri,1].axhline(0,color="grey",ls="--")
        axes[ri,1].set(xlabel="alpha = C/rho",ylabel="Objective(full-support) - objective(one)",
                      title="Independent direction minimization")
        for ax in axes[ri]: ax.axvline(r["independent_full_vs_one_crossing"],color="orange",ls="--",alpha=.8)
    fig.suptitle("Saved-center diagnosis: observed 128-to-1 transitions; targets 2, 4, 8 skipped")
    fig.savefig(OUT/"support_transitions.png",dpi=170)
    plt.close(fig)
    print(json.dumps({"certified_centers":len(certificates),"proposal_checks":len(proposals),
        "trace_counts":dict(traces),"minimum_exclusion_margin":min(float(c['margin_lower']) for c in certificates),
        "minimum_proposal_objective_excess":min(p['objective_excess_over_feasible_witness'] for p in proposals)}))


if __name__=="__main__":
    main()
