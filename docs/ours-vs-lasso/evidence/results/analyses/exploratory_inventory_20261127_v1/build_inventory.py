"""Read saved summaries and produce a dated experiment inventory. No training."""
from pathlib import Path
import hashlib
import html
import json
import shutil
from collections import defaultdict

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'results/analyses/exploratory_inventory_20261127_v1'
REPORT = REPO / 'docs/reports/EXPLORATORY_MODIFICATIONS_20261127.html'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, value): p.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
def esc(v): return html.escape(str(v))

# Counts are unique completed trainings added by a research round, including
# its stopped parent when a continuation is the authoritative combined report.
studies = [
 ('P1','parameter_lassonet_20261028_v1','Oct 28','Parameter sensitivity and matched LassoNet reference',264,0,'264 new jobs; per-instance repeated splits are not independent datasets.'),
 ('P2','grid_skip_20261029_v1','Oct 29','Full 3×3×3 grid and predictive-skip on/off',116,0,'108 grid fits and 8 skip paths; XOR128/512 skip on/off each recovers 100% on both instances.'),
 ('P3','dense_grid_20261029_v1','Oct 29','Dense 5×5×5 grid and upper-C checks',428,108,'536 evaluations; 108 are reused P2 outcomes, not new fits.'),
 ('P4','predictive_scaling_20261030_v1','Oct 30','Larger C/rho/lr values and frozen response predictions',64,0,'16 unseen triples; response-model assessment, not an architecture change.'),
 ('P5','relationship_20261101_continuation_v1','Nov 1','C × rho × learning-rate factorial; observed and fresh inputs',96,0,'44 preserved plus 52 new in continuation; 96 unique completed fits in the round.'),
 ('A1','adaptive_alpha_20261108_v1','Nov 8','Adaptive alpha from target m=K,2K,4K',16,0,'Ring/XOR128; all arms 100%; adaptive targets collapse to alpha=0.'),
 ('A2','harder_alpha_20261109_v1','Nov 9','Adaptive targets versus fixed C and explicit alpha=0',40,0,'XOR512 and mixed tasks at 512/1024; all adaptive trajectories equal alpha=0.'),
 ('X1','xor_path_20261109_v1','Nov 9','Duration, penalty strength and predetermined ramp',10,0,'Current long arms: 9,600 updates; full-path LassoNet uses 74,503/73,282 updates.'),
 ('X2','xor_components_20261109_v1','Nov 9','Equal-update LassoNet component ablations',16,0,'8 arms × 2 inputs; 24,000 supervised updates per arm.'),
 ('X3','xor_hierarchy_20261111_continuation_v1','Nov 10–11','Independent selector and hierarchy M=10 / M=1',8,0,'6 preserved plus 2 new in continuation; 8 unique fits, not 14.'),
 ('X4','xor_hierarchy_path_20261112_v1','Nov 14','Hierarchy × fixed strong C / increasing C',8,4,'12 displayed outcomes; 4 are earlier X3 controls.'),
 ('X5','xor_raw_20261118_v1','Nov 18','Remove square channels',2,2,'2 new raw fits and 2 saved X2 square controls.'),
 ('X6','xor_update_20261119_v1','Nov 19','Optimizer switch and more frequent prox/dual separately',4,2,'4 new fits and 2 saved X2 controls.'),
 ('X7','xor_combined_20261120_v1','Nov 20','Optimizer switch plus minibatch prox/dual',2,6,'2 new fits and 6 saved X2/X6 controls; completes the 2×2.'),
 ('X8','xor_bidirectional_20261121_v1','Nov 21','Freshly trained reciprocal scaling/optimizer/cadence swaps',16,0,'One shared observed input pair; new paired training seeds and controls.'),
 ('X9','xor_structural_20261123_continuation_v1','Nov 23','Reciprocal structural changes and progressive combinations',50,0,'15 preserved plus 35 new in continuation; 36 single/bridge fits and 14 progressive fits.'),
 ('X10','xor_mechanism_20261124_continuation_v1','Nov 24','Parameterization bridge and joint RatioNorm mechanism tests',28,0,'1 preserved plus 27 new; 14 initial and 14 admitted stage-2 fits. Confirmation not admitted.'),
]

# Changes, exact recipient/control, observed outcomes, and their claim boundary.
entries = []
def add(group, change, comparison, outcome, limit, sources):
    entries.append(dict(group=group,change=change,comparison=comparison,outcome=outcome,limit=limit,sources=sources.split()))
add('Parameter and support policy','C / rho / learning-rate search','One-factor, 3³, 5³, upper-C and larger-scale/factorial checks','Completed P1–P5; conditional response patterns, no universally selected triple.','Parameter studies retain their own inputs, initialization and frozen claims.','P1 P2 P3 P4 P5')
add('Parameter and support policy','Adaptive alpha: m=K, 2K, 4K','Fixed C=.01 versus each target; rho=1','Ring/XOR128: every arm 100% / 100%; all adaptive updates choose alpha=0.','No effective comparison among target multipliers was achieved.','A1')
add('Parameter and support policy','Explicit alpha=0 and harder adaptive tasks','Five paired arms on each task/dimension','XOR512: all 0% / 0%; fixed C beats alpha=0 on 2 of 8 datasets and ties on 6.','All adaptive arms collapse to alpha=0; mixed-task values are in the detailed table.','A2')
add('Training and penalty schedule','Longer current training','120 versus 800 epochs at C=.01','0% / 0% → 0% / 0%.','No duration benefit in this tested range; not a universal training-length result.','X1')
add('Training and penalty schedule','Stronger fixed C','C=.01 versus .1 at 800 epochs; later C=1 at 2,400 epochs','All tested current and hierarchy arms 0% / 0%.','Strength is conditional on the specified rho, learning rate, model and updates.','X1 X4')
add('Training and penalty schedule','Warmup plus increasing RatioNorm','Current fixed endpoint versus predetermined ramp','0% / 0% for both schedules.','Zero-ratio warmup retains consensus; it is not loss-only pretraining.','X1 X4')
add('Training and penalty schedule','Penalty path exchanges','Ours: equal-total-C path; LassoNet: fixed mean lambda instead of path','O_path 0% / 0%; L_fixed unresolved 0–100% / 0–100%.','Tied first-removal scores do not demonstrate recovery or path irrelevance.','X9')
add('Input representation','Train-only z-score ↔ affine scaling','Within each recipient; other settings fixed','Ours stays 0% / 0%. LassoNet X2: 100% / 100%; X8: 100% / 0%, same as its native control.','No successful z-score transfer to ours; native controls differ across rounds.','X2 X8')
add('Input representation','Remove square channels from ours','Raw input versus local raw+square','Both 0% / 0%, also replicated in X9.','Norm-rank changes alone are not a Recall@2 gain.','X5 X9')
add('Input representation','Add square channels to LassoNet','L_square versus L_native','100% / 100% → 0% / 0%.','Harm is established for this recipient and configuration.','X9')
add('Skip and hierarchy','Remove additive skip prediction','LassoNet skip off; selector and hierarchy retained','100% / 100% retained in P2, X2 and X9.','This does not remove the selection/hierarchy mechanism; zero-norm guard activates in no-skip arms.','P2 X2 X9')
add('Skip and hierarchy','Add predictive skip to ours','O_skip versus O_native','0% / 0% → 0% / 0%.','Uses the existing signed effective gate, not a free unpenalized selector.','X9')
add('Skip and hierarchy','Independent selector without coupling','Direct input A plus independent theta versus current model','0% / 0%.','Deliberate disconnected negative control; changes coordinates and readout.','X3 X9')
add('Skip and hierarchy','Borrow hierarchy M=10','Independent theta/direct A with versus without max|A_j|≤10|theta_j|','Coupled and uncoupled both 0% / 0%; current also 0% / 0%.','Within-bridge coupling and whole-transfer effects are different comparisons.','X3 X9')
add('Skip and hierarchy','Tighter hierarchy M=1','M=1 versus M=10 and current','All 0% / 0%; projection active.','No preferred M established.','X3')
add('Skip and hierarchy','Remove LassoNet hierarchy','Keep predictive skip/group-L1; free nonlinear input weights','Unresolved 0–100% / 0–100%.','X2 has 512-way censoring; X9 ties at removal. Neither establishes 100% recovery.','X2 X9')
add('Optimizer and feedback','Transfer Adam→SGD momentum to ours','300 Adam updates then SGD .9 versus continuous Adam','Both 0% / 0%.','Fixed learning rate; no claim about all SGD tuning.','X6 X8')
add('Optimizer and feedback','Transfer continuous Adam to LassoNet','L_adam versus L_native','X8: 100% / 0% → 100% / 100%.','Benefit occurs on the second input only; not a universal optimizer ranking.','X8')
add('Optimizer and feedback','Reset LassoNet momentum','Reset SGD state at each path point; retain weights','100% / 100% retained.','Momentum continuation not necessary in this tested configuration.','X2')
add('Optimizer and feedback','Remove weight continuation','Restore dense weights at each point, compared with optimizer-reset control','100% / 100% → 0% / 0%.','Evidence for weight continuation in LassoNet; ours already preserves weights.','X2')
add('Optimizer and feedback','More frequent RatioNorm feedback','Ours prox and dual each minibatch instead of each epoch','0% / 0% → 0% / 0%.','Changes ADMM dynamics and cost; not LassoNet joint prox.','X6 X8')
add('Optimizer and feedback','Delay LassoNet joint prox','Every 10 updates with accumulated coefficient versus every update','X8: 100% / 0% retained.','Hierarchy enforcement is delayed too; this is not an ADMM transplant.','X8')
add('Coordinates and penalty delivery','Matrix-split bridge in ours','Direct A with A=Z consensus and group RatioNorm each minibatch','O_matrix 0% / 0%.','Changes parameterization, consensus geometry and cadence together.','X9')
add('Coordinates and penalty delivery','Direct group RatioNorm update','O_direct versus O_matrix in direct coordinates','Both 0% / 0%.','Direct coefficient lr*C differs from split C/rho; no pure parameterization claim.','X9')
add('Coordinates and penalty delivery','LassoNet scalar split with L1','L_split_l1 versus native joint group-L1/hierarchy','Unresolved 0–100% / 0–100%; all features censored.','Failed informative ranking prevents a clean penalty attribution through this bridge.','X9')
add('Coordinates and penalty delivery','L1→RatioNorm within LassoNet split','L_split_ratio versus L_split_l1','Both unresolved 0–100% / 0–100%.','No demonstrated superiority or equivalence from the tie.','X9')
add('Coordinates and penalty delivery','L1 diagnostic in ours','Signed L1 z-step instead of signed RatioNorm z-step','0% / 0% → 100% / 0%.','One-instance gain only; main method and progressive arms remain RatioNorm-only.','X9')
add('Coordinates and penalty delivery','Signed→magnitude scalar coordinate','O_absolute versus signed factorized O_native','Both 0% / 0%.','RatioNorm value unchanged, but split geometry changes.','X10')
add('Coordinates and penalty delivery','Factorized→direct under the same scalar split','O_scalar_direct versus O_absolute','Both 0% / 0%.','This comparison holds the norm-coordinate scalar objective fixed.','X10')
add('Coordinates and penalty delivery','Joint RatioNorm in LassoNet structure','Gradient-calibrated multipliers .1, 1, 10 versus group-L1 reference','Small: [0–100%] / [50–100%]; center: [50–100%] / [50–100%]; strong: 50% / 50%; reference: 100% / 100%.','Finite three-step descent, not exact joint prox. Strong final/last-nonempty norm recovery is 0% / 0%.','X10')
add('Output head','LassoNet two logits→one','Difference-logit construction with matched initial probability','X9: 100% / 100% → 100% / 0%.','Also changes selector geometry, not only CE versus BCE.','X9')
add('Output head','Our one logit→two','Symmetric logits with matched initial probability','0% / 0% retained.','No rescue of our baseline.','X9')
add('Output head','One logit in joint RatioNorm recipient','L_ratio_one versus strong recipient','50% / 50% retained.','Effect differs from group-L1 recipient; configuration matters.','X10')
add('Combinations','Optimizer switch + frequent feedback','Complete 2×2 in ours','Every cell 0% / 0%; interaction 0 / 0 pp.','A zero effect at a recovery floor does not establish universal irrelevance.','X7')
add('Combinations','Hierarchy + increasing C','Current/hierarchy × fixed1/ramp, with C=.01 controls','All cells 0% / 0%; primary hierarchy ramp-minus-fixed1 effect 0 / 0 pp.','Only within-parameterization schedule contrast is isolated.','X4')
add('Combinations','Raw + predictive skip','O_raw_skip; raw-by-skip 2×2','All four cells 0% / 0%; interaction 0 / 0 pp.','Each arm starts anew with paired batches.','X9')
add('Combinations','Raw + skip + independent selector bridge','O_raw_skip_independent','0% / 0%.','Required uncoupled construction control.','X9')
add('Combinations','Raw + skip + hierarchy','O_raw_skip_hierarchy versus raw+skip and uncoupled bridge','0% / 0%.','No whole-transfer or within-bridge coupling gain.','X9')
add('Combinations','Raw + skip + hierarchy + increasing C','Final predeclared current progressive prefix','0% / 0%.','One fixed cumulative ordering; not every subset/order.','X9')
add('Combinations','Square + skip removal in LassoNet','L_square_no_skip; square-by-skip-removal 2×2','0% / 0%; interaction 0 / 0 pp.','Removing skip does not repair this square-induced failure.','X9')
add('Combinations','Square + no skip + no hierarchy (+ fixed penalty)','Two further LassoNet cumulative prefixes','Both unresolved 0–100% / 0–100%.','Selector disconnection control; nominal 100% is not recovery.','X9')
add('Combinations','Magnitude/direct parameterization × raw inputs','O_absolute_raw and O_scalar_direct_raw with square controls','All cells 0% / 0%; interaction 0 / 0 pp.','Separates parameterization conditional on common scalar split.','X10')
add('Combinations','Affine scaling in strong joint RatioNorm','Affine-only versus strong recipient','50% / 50% → 50% / 0%.','Harm occurs only on input 2.','X10')
add('Combinations','One logit + affine in strong joint RatioNorm','Full head-by-scaling 2×2','Combined 50% / 50%; interaction 0 / +50 pp.','Interaction does not repeat in both inputs.','X10')
add('Combinations','Previous joint RatioNorm prefix + continuous Adam','Cumulative optimizer transfer','50% / 50% retained.','No incremental recovery gain.','X10')
add('Combinations','Previous prefix + square channels','Final joint RatioNorm cumulative prefix','50% / 50% → 0% / 0%.','Main penalty remains RatioNorm; this tested prefix fails.','X10')

pending = [
 ('Joint solver precision audit: 3/10/30/100 steps','Proposed Nov 26; not executed','Saved subproblems first. Hitting the three-step cap alone is not evidence of nonconvergence.'),
 ('Full training with more complete local joint solves','Proposed; not executed','No new Recall@2 outcome exists.'),
 ('Uniform relative-growth constraint on all feature groups','Proposed; not implemented/tested','A new constraint, still RatioNorm-only; no true-support-driven intervention.'),
 ('Conditional delivery-withdrawal pair and 40 fresh fits','Registered Nov 24, not admitted','No development candidate met unambiguous 100% on both inputs.'),
 ('All possible component subsets/orderings, global joint prox, universal best hyperparameters','Not established','Fixed chains, bounded local algorithms and small exploratory input sets do not cover these claims.'),
]

def pct(x): return f'{100*x:g}%'
def evaluation(r):
    e=r.get('evaluation',r)
    value=e.get('recall_at_k',e.get('recall'))
    lo=e.get('recall_at_k_lower',e.get('lower',value));hi=e.get('recall_at_k_upper',e.get('upper',value))
    assert value is not None and 0<=lo<=hi<=1
    return dict(nominal=value,lower=lo,upper=hi)
def shown(e): return pct(e['lower']) if e['lower']==e['upper'] else f"{pct(e['lower'])}–{pct(e['upper'])} (unresolved tie)"

if OUT.exists() or REPORT.exists(): raise FileExistsError('Dated inventory already exists')
OUT.mkdir(parents=True)
sources={};catalog=[];outcomes=[]
for key,name,date,title,new,reused,note in studies:
    root=REPO/'results/studies'/name;c=read(root/'completion.json');s=read(root/'summary.json')
    recorded=c.get('summary_sha256',c.get('files',{}).get('summary.json',c.get('report_artifact_hashes',{}).get('summary.json')))
    assert recorded and sha(root/'summary.json')==recorded,(name,'summary hash')
    assert sha(root/'freeze.json')==c['freeze_sha256'],(name,'freeze')
    for p in (root/'completion.json',root/'summary.json',root/'SUMMARY.md',root/'freeze.json'):
        sources[p.relative_to(REPO).as_posix()]=sha(p)
    catalog.append(dict(key=key,root=name,date=date,title=title,new_trainings_in_round=new,reused_from_other_rounds=reused,note=note,status=s['status']))
    if key[0] in ('A','X'):
        for r in s['rows']:
            outcomes.append(dict(study=key,job_id=r['job_id'],arm=r['arm'],instance=r['instance'],
                task=r.get('task','xor'),p=r.get('p',128 if key=='A1' else 512),k=r.get('k',2),
                evaluation=evaluation(r),origin=r.get('origin','See round provenance'),
                secondary={n:r[n] for n in ('secondary_readout','final_norm','last_nonempty_norm') if n in r}))
assert len(catalog)==17 and len(outcomes)==214
assert sum(s['new_trainings_in_round'] for s in catalog if s['key'][0] in ('A','X'))==200
assert all(k in {s['key'] for s in catalog} for e in entries for k in e['sources'])

def link(key):
    study=next(s for s in catalog if s['key']==key)
    return f'<a href="../../results/studies/{study["root"]}/SUMMARY.md">{key}</a>'
def table(head,rows):
    return '<div class="table-wrap"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'

overview=table(['Study','Date','Question / modification','Unique new trainings in round','Earlier controls reused','Provenance'],[
    [link(s['key']),esc(s['date']),esc(s['title']),s['new_trainings_in_round'],s['reused_from_other_rounds'],esc(s['note'])] for s in catalog])
groups=[]
for group in dict.fromkeys(e['group'] for e in entries):
    rows=[[esc(e['change']),esc(e['comparison']),esc(e['outcome']),esc(e['limit']),' · '.join(link(k) for k in e['sources'])] for e in entries if e['group']==group]
    groups.append('<h3>'+esc(group)+'</h3>'+table(['Change','Recipient and control','Observed primary recovery','Interpretation boundary','Evidence'],rows))
detail=[]
for s in catalog:
    selected=[r for r in outcomes if r['study']==s['key']]
    if not selected:continue
    pairs=defaultdict(dict)
    for r in selected:
        k=(r['task'],r['p'],r['k'],r['arm']);assert r['instance'] not in pairs[k];pairs[k][r['instance']]=r
    assert all(set(v)=={1,2} for v in pairs.values())
    rows=[[esc(task),p,k,esc(arm),esc(shown(pair[1]['evaluation'])),esc(shown(pair[2]['evaluation']))] for (task,p,k,arm),pair in pairs.items()]
    detail.append(f'<details><summary>{s["key"]} · {esc(s["title"])} · {len(selected)} displayed outcome rows</summary>'+table(['Task','p','K','Frozen arm ID','Instance 1 Recall@K','Instance 2 Recall@K'],rows)+'</details>')

page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Exploratory modification inventory — 27 November 2026</title><style>
*{box-sizing:border-box}body{margin:0;background:#eef3f8;color:#192d40;font:16px/1.6 system-ui,Arial}main{max-width:1400px;margin:30px auto;background:white;padding:38px}h1{font-size:34px;line-height:1.2}h2{margin-top:40px;color:#204f76}h3{margin:28px 0 10px}a{color:#185b93}nav{display:flex;gap:18px;flex-wrap:wrap}.note{padding:18px;background:#edf6f5;border-left:4px solid #2a8780}.table-wrap{overflow-x:auto;margin:14px 0 24px}table{border-collapse:collapse;width:100%;min-width:840px;font-size:14px}th,td{padding:11px;border:1px solid #d6e0e9;text-align:left;vertical-align:top}th{background:#285b81;color:white}tr:nth-child(even){background:#f5f8fb}details{border:1px solid #ccd9e5;margin:12px 0;padding:14px}summary{cursor:pointer;font-weight:600}footer{margin-top:30px;color:#586b7b;font-size:13px}@media(max-width:700px){main{margin:0;padding:20px}h1{font-size:27px}}@media print{main{margin:0;padding:12px}nav{display:none}tr{break-inside:avoid}}
</style><main><h1>All exploratory modifications in the current investigation</h1><p>Evidence snapshot: 27 November 2026. This inventory covers the 17 completed research rounds under <code>results/studies/</code> from 28 October through 24 November. Earlier September/October historical research is outside this current-series inventory; see the <a href="../repository/RESULTS_GUIDE.md">results guide</a>.</p>
<nav><a href="#modifications">Modification table</a><a href="#rounds">Research rounds</a><a href="#outcomes">Every method-arm outcome</a><a href="#pending">Not executed</a></nav>
<div class="note"><strong>Reading the results.</strong> A pair such as 100% / 0% means the two instances within the cited round. Rounds are not pooled. Only Top-K feature recovery is evaluated. Current-family final nonzero norm and LassoNet-family first-removal readouts remain distinct. Exact-score tie intervals describe ambiguous selection, not confidence intervals; nominal 100% is not promoted when its bounds include failure. Most component rounds use 24,000 updates; X1 and earlier full paths have different budgets. Equal updates are not equal FLOPs or time.</div>
<p>There are 12 method-policy rounds A1–X10, comprising 200 unique completed trainings including controls. Their reports display 214 rows because 14 earlier controls are reused. The separate P2 round also contains 8 skip paths. Continuation directories are folded into their original research rounds; copied results are not counted as fresh training. Main variants retain RatioNorm; explicitly labelled L1 references/diagnostics are exceptions.</p>
<section id="modifications"><h2>Modification-by-modification evidence</h2>'''+''.join(groups)+'''</section><section id="rounds"><h2>Research-round ledger</h2>'''+overview+'''</section><section id="outcomes"><h2>Every saved method-arm outcome</h2><p>These tables are generated directly from the checksum-matched saved summaries. The parent reports retain secondary readouts and all implementation diagnostics. P2 skip on/off outcomes are linked in its source report.</p>'''+''.join(detail)+'''</section><section id="pending"><h2>Proposed or gated work without outcomes</h2>'''+table(['Item','Status','Boundary'],[[esc(x) for x in r] for r in pending])+'''</section><footer>This is a retrospective inventory, not a new experiment or a revalidation of every training artifact. Source freezes and summary hashes were checked; no frozen report, metric or scientific job was changed. <a href="LASSONET_VS_RATIONORM_20261121.html">Model diagrams and detailed comparison</a> · <a href="../../results/analyses/exploratory_inventory_20261127_v1/provenance.json">Inventory provenance</a></footer></main></html>'''
REPORT.write_text(page,encoding='utf-8')
write(OUT/'catalog.json',dict(studies=catalog,modifications=entries,pending=pending))
write(OUT/'outcomes.json',outcomes)
shutil.copy2(__file__,OUT/'build_inventory.py')
write(OUT/'provenance.json',dict(date='2026-11-27',scope='current results/studies series',
    source_files=sources,source_summary_hash_checks=17,source_freeze_hash_checks=17,
    modification_rows=len(entries),method_outcome_rows=len(outcomes),new_trainings_started=0,
    scientific_files_modified=0,report_sha256=sha(REPORT),
    files={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}))
print(json.dumps(dict(report=str(REPORT),rounds=len(catalog),modifications=len(entries),method_outcome_rows=len(outcomes))))

