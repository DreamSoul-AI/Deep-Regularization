"""Audit transformed parameter coordinates using frozen saved Top-K data only."""
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
import json
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import Patch
import numpy as np
from plot_dense_topk_lines import load_verified, sha

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'results/studies/dense_grid_20261029_v1'
OUT = ROOT / 'results/figures/dense_topk_lines_20261030'


def half_log(value):
    v = round(2 * math.log10(value))
    assert abs(2 * math.log10(value) - v) < 1e-10
    return v


def endpoint(row):
    return {k: row[k] for k in ('job_id', 'task', 'instance', 'C', 'rho', 'lr', 'recall_at_2')} | {
        'alpha_C_over_rho': row['C']/row['rho'], 'beta_lr_times_rho': row['lr']*row['rho']}


def sign_counts(records, key='delta_pp'):
    counter = Counter('increase' if r[key] > 0 else 'decrease' if r[key] < 0 else 'equal' for r in records)
    return {'denominator': len(records), **{k: counter[k] for k in ('increase', 'decrease', 'equal')}}


def summarize(records, key='delta_pp'):
    return {'overall': sign_counts(records, key),
            'by_task': {t: sign_counts([r for r in records if r['task'] == t], key) for t in ('ring', 'xor')},
            'by_instance': {f'{t}_{i}': sign_counts([r for r in records if r['task'] == t and r['instance'] == i], key)
                            for t in ('ring', 'xor') for i in (1, 2)}}


def comparisons(grouped, coordinate):
    adjacent, all_pairs, trajectories = [], [], []
    for key, values in sorted(grouped.items()):
        values = sorted(values, key=lambda r: r[coordinate])
        if len(values) < 2:
            continue
        trajectory = {'task': values[0]['task'], 'instance': values[0]['instance'],
                      'levels': len(values), 'varying': len({r['recall_at_2'] for r in values}) > 1,
                      'range_pp': 100*(max(r['recall_at_2'] for r in values)-min(r['recall_at_2'] for r in values)),
                      'points': [endpoint(r) for r in values]}
        trajectories.append(trajectory)
        for ia, ib in combinations(range(len(values)), 2):
            a, b = values[ia], values[ib]
            entry = {'task': a['task'], 'instance': a['instance'],
                     'delta_pp': 100*(b['recall_at_2']-a['recall_at_2']), 'low': endpoint(a), 'high': endpoint(b)}
            all_pairs.append(entry)
            if ib == ia + 1:
                adjacent.append(entry)
    return {'unit': 'within one saved task/data instance; overlapping comparisons are not independent repetitions',
            'orientation': f'higher {coordinate} minus lower {coordinate}',
            'testable_trajectories': len(trajectories),
            'varying_trajectories': sum(r['varying'] for r in trajectories),
            'constant_trajectories': sum(not r['varying'] for r in trajectories),
            'full_100pp_range_trajectories': sum(r['range_pp'] == 100 for r in trajectories),
            'adjacent_pairs': summarize(adjacent), 'all_pairs': summarize(all_pairs),
            'trajectories': trajectories}, adjacent, all_pairs


def main():
    completion_before = sha(STUDY/'completion.json')
    rows, result_hashes = load_verified(STUDY)
    main_rows = [dict(r) for r in rows if r['region'] == 'main']
    for r in main_rows:
        r['ci'], r['ri'], r['li'] = (half_log(r[k]) for k in ('C', 'rho', 'lr'))
        r['ai'], r['bi'] = r['ci']-r['ri'], r['ri']+r['li']
    lookup = {(r['task'], r['instance'], r['ai'], r['ri'], r['li']): r for r in main_rows}
    assert len(lookup) == 500
    alphas = sorted({r['ai'] for r in main_rows})
    rho_indices = sorted({r['ri'] for r in main_rows})
    lr_indices = sorted({r['li'] for r in main_rows})
    grouped_alpha = defaultdict(list)
    grouped_fixed_rho = defaultdict(list)
    grouped_alpha_beta = defaultdict(list)
    for r in main_rows:
        grouped_alpha[r['task'], r['instance'], r['ai'], r['li']].append(r)
        grouped_fixed_rho[r['task'], r['instance'], r['ri'], r['li']].append(r)
        grouped_alpha_beta[r['task'], r['instance'], r['ai'], r['bi']].append(r)
    equal_alpha, alpha_adj, alpha_all = comparisons(grouped_alpha, 'rho')
    alpha_trends, trend_adj, trend_all = comparisons(grouped_fixed_rho, 'C')
    equal_ab, ab_adj, ab_all = comparisons(grouped_alpha_beta, 'rho')
    assert equal_alpha['testable_trajectories'] == 140 and len(alpha_adj) == 320 and len(alpha_all) == 600
    assert alpha_trends['testable_trajectories'] == 100 and len(trend_adj) == 400 and len(trend_all) == 1000
    alpha_trends['orientation'] = 'higher alpha=C/rho (higher C at fixed rho and lr) minus lower alpha'
    alpha_trends['nondecreasing_trajectories'] = sum(all(b['recall_at_2'] >= a['recall_at_2'] for a,b in zip(t['points'],t['points'][1:])) for t in alpha_trends['trajectories'])
    alpha_trends['nonincreasing_trajectories'] = sum(all(b['recall_at_2'] <= a['recall_at_2'] for a,b in zip(t['points'],t['points'][1:])) for t in alpha_trends['trajectories'])
    alpha_trends['mixed_direction_trajectories'] = sum(any(b['recall_at_2'] > a['recall_at_2'] for a,b in zip(t['points'],t['points'][1:])) and any(b['recall_at_2'] < a['recall_at_2'] for a,b in zip(t['points'],t['points'][1:])) for t in alpha_trends['trajectories'])
    rects, comp = [], []
    for task in ('ring', 'xor'):
        for instance in (1, 2):
            for ai in alphas:
                rs = sorted({r['ri'] for r in main_rows if r['ai']==ai})
                for rlo, rhi in combinations(rs,2):
                    for llo,lhi in combinations(lr_indices,2):
                        a,b,c,d = [lookup[task,instance,ai,ri,li] for ri,li in ((rlo,llo),(rlo,lhi),(rhi,llo),(rhi,lhi))]
                        entry = {'task': task, 'instance': instance, 'log10_alpha': ai/2,
                                 'delta_pp': 100*((d['recall_at_2']-c['recall_at_2'])-(b['recall_at_2']-a['recall_at_2'])),
                                 'adjacent': rhi-rlo==1 and lhi-llo==1,
                                 'rho_low_lr_low':endpoint(a), 'rho_low_lr_high':endpoint(b),
                                 'rho_high_lr_low':endpoint(c), 'rho_high_lr_high':endpoint(d)}
                        rects.append(entry)
                        if entry['adjacent']:
                            item = {'task':task,'instance':instance,'log10_alpha':ai/2,
                                    'rho_only_delta_pp':100*(d['recall_at_2']-b['recall_at_2']),
                                    'lower_lr_at_high_rho_delta_pp':100*(c['recall_at_2']-d['recall_at_2']),
                                    'compensated_vs_baseline_delta_pp':100*(c['recall_at_2']-b['recall_at_2']),
                                    'baseline':endpoint(b), 'high_rho_same_lr':endpoint(d), 'compensated':endpoint(c)}
                            assert math.isclose(b['lr']*b['rho'], c['lr']*c['rho'], rel_tol=1e-12)
                            comp.append(item)
    assert len(rects)==1200 and len(comp)==256
    def compensation_summary(records):
        loss=[r for r in records if r['rho_only_delta_pp']<0]
        return {'total_squares':len(records), 'higher_rho_at_same_lr':sign_counts(records,'rho_only_delta_pp'),
                'lower_lr_at_high_rho':sign_counts(records,'lower_lr_at_high_rho_delta_pp'),
                'same_alpha_beta_endpoints':sign_counts(records,'compensated_vs_baseline_delta_pp'),
                'rho_loss_subset':{'denominator':len(loss),
                    'lower_lr_improves':sum(r['lower_lr_at_high_rho_delta_pp']>0 for r in loss),
                    'lower_lr_ties':sum(r['lower_lr_at_high_rho_delta_pp']==0 for r in loss),
                    'lower_lr_worsens':sum(r['lower_lr_at_high_rho_delta_pp']<0 for r in loss),
                    'fully_recovers_baseline_or_better':sum(r['compensated_vs_baseline_delta_pp']>=0 for r in loss),
                    'still_below_baseline':sum(r['compensated_vs_baseline_delta_pp']<0 for r in loss)}}
    compensation = {'unit':'adjacent squares at fixed alpha; rho and C rise sqrt(10), lr falls sqrt(10)',
                    'interpretation':'descriptive compensation; rho-only label means only rho changes in transformed coordinates, with C co-varying',
                    'overall':compensation_summary(comp),
                    'by_task':{t:compensation_summary([r for r in comp if r['task']==t]) for t in ('ring','xor')},
                    'comparisons':comp}
    def paired_example(pairs, predicate):
        buckets=defaultdict(list)
        for e in pairs:
            k=(e['task'],e['low']['C'],e['low']['rho'],e['low']['lr'],e['high']['C'],e['high']['rho'],e['high']['lr'])
            buckets[k].append(e)
        eligible=[v for v in buckets.values() if len(v)==2 and all(predicate(e) for e in v)]
        eligible.sort(key=lambda v:(-sum(abs(e['delta_pp']) for e in v),str(v[0]['low']['job_id'])))
        return sorted(eligible[0],key=lambda e:e['instance']) if eligible else []
    examples={
        'equal_alpha_fixed_lr_both_instances_decrease':paired_example(alpha_all,lambda e:e['delta_pp']<0),
        'larger_alpha_both_instances_decrease':paired_example(trend_adj,lambda e:e['delta_pp']<0),
        'larger_alpha_both_instances_increase':paired_example(trend_adj,lambda e:e['delta_pp']>0),
        'equal_alpha_beta_both_instances_decrease':paired_example(ab_adj,lambda e:e['delta_pp']<0)}
    coverage=[{'log10_alpha':ai/2,'alpha':10**(ai/2),
               'rho_levels':[10**(ri/2) for ri in sorted({r['ri'] for r in main_rows if r['ai']==ai})],
               'unique_parameter_cells':len({(r['ai'],r['ri'],r['li']) for r in main_rows if r['ai']==ai}),
               'saved_evaluations':sum(r['ai']==ai for r in main_rows)} for ai in alphas]
    audit={'metadata':{'metric':'Recall@2','verified_rows':536,'analyzed_main_rows':500,'excluded_upper_C_rows':36,
                       'new_trainings':0,'source_freeze_sha256':sha(STUDY/'freeze.json'),'source_completion_sha256':completion_before,
                       'epochs':120,'independent_instances_per_task':2,'p':128,
                       'status':'exploratory reanalysis of previously observed datasets; no fresh confirmation',
                       'coordinate_key_rule':'exact half-decade integer indices; original float parameter values retained in endpoints',
                       'directional_counts_warning':'overlapping finite differences are descriptions, not independent trials or probabilities'},
           'grid_coverage':{'transformed_rectangular_candidate_cells':9*5*5,'observed_cells':125,
                            'missing_cells':9*5*5-125,'per_alpha':coverage,
                            'full_rho_coverage_alpha':.01,
                            'caveat':'Changing rho at fixed alpha changes original C too. Transformed grid is a diagonal band, not a full alpha-by-rho rectangle; no extrapolation or interpolation.'},
           'equal_alpha_fixed_lr':equal_alpha,'fixed_rho_alpha_trends':alpha_trends,
           'equal_alpha_beta':equal_ab,'compensation_adjacent':compensation,
           'rho_lr_interaction_fixed_alpha':{'definition':'[Y(rho_hi,lr_hi)-Y(rho_hi,lr_lo)]-[Y(rho_lo,lr_hi)-Y(rho_lo,lr_lo)]',
                 'unit':'within-instance measured rectangles in transformed coordinates; C co-varies with rho',
                 'all_rectangles':summarize(rects),'adjacent_rectangles':summarize([r for r in rects if r['adjacent']]),
                 'nonzero_all':sum(r['delta_pp']!=0 for r in rects),'nonzero_adjacent':sum(r['delta_pp']!=0 for r in rects if r['adjacent']),
                 'records':rects},'examples':examples,'source_result_hashes':result_hashes}
    # The one alpha with all five observed rho levels: no missing cells or smoothing.
    font_path=Path('C:/Windows/Fonts/msyh.ttc')
    fontManager.addfont(str(font_path))
    plt.rcParams.update({'font.family':FontProperties(fname=str(font_path)).get_name(),'axes.unicode_minus':False,
                         'font.size':14,'savefig.dpi':240})
    colors=['#F0F2F4','#DAB56A','#006B5B']
    cmap=ListedColormap(colors)
    norm=BoundaryNorm([-.25,.25,.75,1.25],3)
    fig,axes=plt.subplots(2,2,figsize=(10,7.8))
    fig.subplots_adjust(left=.09,right=.97,bottom=.20,top=.77,wspace=.22,hspace=.39)
    fig.suptitle('相同 C/rho 下，结果仍随 rho 与学习率改变',fontsize=21,fontweight='bold',y=.975)
    fig.text(.5,.905,'C/rho = 0.01；逐实例 Top-K 恢复率（Recall@2，%）',ha='center',fontsize=15)
    figure_values={}
    for ti,task in enumerate(('ring','xor')):
        for ii,instance in enumerate((1,2)):
            ax=axes[ti,ii]
            matrix=np.array([[lookup[task,instance,-4,ri,li]['recall_at_2'] for li in lr_indices] for ri in rho_indices])
            figure_values[f'{task}_{instance}']=(matrix*100).tolist()
            ax.imshow(matrix,origin='lower',cmap=cmap,norm=norm,aspect='auto',interpolation='none')
            for ri in range(5):
                for li in range(5):
                    ax.text(li,ri,f'{matrix[ri,li]*100:.0f}',ha='center',va='center',fontsize=14,
                            color='white' if matrix[ri,li]==1 else '#172B3A')
            ax.set_xticks(range(5),[f'{x/2:g}' for x in lr_indices])
            ax.set_yticks(range(5),[f'{x/2:g}' for x in rho_indices])
            ax.set_xticks(np.arange(-.5,5,1),minor=True)
            ax.set_yticks(np.arange(-.5,5,1),minor=True)
            ax.grid(which='minor',color='white',linewidth=2)
            ax.tick_params(which='both',length=0,pad=6,labelsize=14)
            ax.set_title(f'{task.upper() if task == "xor" else task.title()} · 实例 {instance}',fontsize=17,pad=10)
            for spine in ax.spines.values():spine.set_visible(False)
    fig.supxlabel(r'$\log_{10}$(学习率)',fontsize=16,y=.132)
    fig.supylabel(r'$\log_{10}$(rho)',fontsize=16,x=.015)
    fig.legend(handles=[Patch(facecolor=color,label=f'{v}%') for color,v in zip(colors,(0,50,100))],
               loc='lower center',bbox_to_anchor=(.5,.058),ncol=3,frameon=False,fontsize=14)
    fig.text(.5,.018,'rho 改变时 C 同比例改变；同一任务两个已观察实例；仅显示实测格点',ha='center',fontsize=12.5,color='#475569')
    image_path=OUT/'10_topk_ratio_coordinates.png'
    fig.savefig(image_path,facecolor='white')
    plt.close(fig)
    audit['figure']={'path':str(image_path.relative_to(ROOT)).replace('\\','/'),'sha256':sha(image_path),
                     'alpha':.01,'row_order':'rho ascending','column_order':'lr ascending','per_instance_percent':figure_values}
    assert sha(STUDY/'completion.json')==completion_before
    assert all(sha(STUDY/path)==digest for path,digest in result_hashes.items())
    audit['analysis_script_sha256']=sha(Path(__file__))
    audit_path=OUT/'ratio_coordinate_audit.json'
    audit_path.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k: {kk:vv for kk,vv in audit[k].items() if kk not in ('trajectories','comparisons','records')} for k in ('equal_alpha_fixed_lr','fixed_rho_alpha_trends','equal_alpha_beta','compensation_adjacent','rho_lr_interaction_fixed_alpha','examples')},ensure_ascii=False))
    print(json.dumps({'audit_sha256':sha(audit_path),'figure_sha256':sha(image_path),'script_sha256':sha(Path(__file__))}))

if __name__=='__main__':main()
