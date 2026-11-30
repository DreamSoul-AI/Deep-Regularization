"""Build an editable English joint-parameter evidence report. Saved data only."""
import hashlib,json
from pathlib import Path
from collections import Counter,defaultdict
R=Path(__file__).resolve().parents[2]
S=R/'results/studies/dense_grid_20261029_v1'
F=R/'results/figures/dense_topk_lines_20261030'
OUT=R/'docs/reports/TOPK_PARAMETER_CLAIMS_20261030.docx'
PDF=OUT.with_suffix('.pdf')
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
P=read(F/'provenance.json'); comp=read(S/'completion.json'); protocol=read(S/'study.json'); rows=read(S/'summary.json')['rows']
assert sha(S/'freeze.json')=='930881d7d07d308d51969bf69613cb3472137045c1e6479892f7d0cc51ce59dd'
assert sha(S/'completion.json')==P['completion_sha256'] and comp['status']=='complete'
assert sha(S/'summary.json')==P['summary_sha256']==comp['summary_sha256']
assert sha(S/'study.json')==read(S/'freeze.json')['files']['study.json']
jobs={j['job_id']:j for j in protocol['all_jobs']}; hashes={}; identities=defaultdict(set)
assert len(rows)==len(jobs)==536 and {r['job_id'] for r in rows}==set(jobs)
assert Counter(r['source'] for r in rows)=={'new':428,'reused':108}
assert Counter(r['region'] for r in rows)=={'main':500,'upper_C':36}
for r in rows:
 j=jobs[r['job_id']]; folder='jobs' if r['source']=='new' else 'reused_jobs'; rel=f"{folder}/{r['job_id']}/result.json"; result=read(S/rel); accepted=read(S/folder/r['job_id']/'accepted_job.json')
 assert sha(S/rel)==accepted['result_sha256']==P['source_result_hashes'][rel]
 assert result['status']=='complete_audited' and result['input_sha256']==j['input_sha256']
 assert r['recall_at_2']==result['evaluation']['recall_at_k']==r['recall_lower']==r['recall_upper']
 assert all(r[k]==j[k] for k in ('task','instance','p','region','source'))
 assert all(r[k]==j['config'][k] for k in ('C','rho','lr')) and j['config']['epochs']==120
 hashes[rel]=sha(S/rel); identities[(r['task'],r['instance'])].add((j['input_sha256'],j['config']['seed']))
assert len(identities)==4 and all(len(x)==1 for x in identities.values())
def count(rs):
 g=defaultdict(list)
 for r in rs:g[(r['C'],r['rho'],r['lr'])].append(r)
 assert all({(r['task'],r['instance']) for r in v}==set(identities) for v in g.values())
 return [sum(all(r['recall_at_2']==1 for r in v) for v in g.values()),len(g)]
main=[r for r in rows if r['region']=='main']; window=[r for r in main if r['rho']<=1 and .0003162<r['lr']<.003163]
counts={'lower_C_window':count([r for r in window if r['C']<=.01]),'higher_C_same_window':count([r for r in window if r['C']>.01]),'smallest_lr':count([r for r in main if r['lr']==.0001]),'largest_rho':count([r for r in main if r['rho']==10]),'upper_C_extension':count([r for r in rows if r['region']=='upper_C'])}
assert counts=={'lower_C_window':[26,27],'higher_C_same_window':[5,18],'smallest_lr':[0,25],'largest_rho':[0,25],'upper_C_extension':[0,9]}
contrasts=[]
for x in P['focused_crossovers']:
 vals=[]
 for v in x['x']:
  rr=sorted([r for r in main if r['task']==x['task'] and r[x['varying']]==v and all(r[k]==a for k,a in (x['line']|x['fixed']).items())],key=lambda r:r['instance'])
  assert len(rr)==2; vals.append([r['recall_at_2']*100 for r in rr])
 assert [sum(v)/2 for v in vals]==x['mean_percent']
 contrasts.append(x|{'per_instance_endpoints_percent':vals})
cs=sorted({r['C'] for r in rows}); means=[sum(r['recall_at_2']*100 for r in rows if r['task']=='ring' and r['C']==c and r['rho']==.1 and r['lr']==.001)/2 for c in cs]
assert means==[100,100,75,25,100,100]
# Additional patterns remain descriptive functions of the same saved rows.
low_cs=sorted({r['C'] for r in main})[:3]
lrs=sorted({r['lr'] for r in main})
rhos=sorted({r['rho'] for r in main})
central=[r for r in main if r['C'] in low_cs and r['rho']<=1]
def task_count(rs):
 g=defaultdict(list)
 for r in rs:g[(r['C'],r['rho'],r['lr'])].append(r)
 assert len(g)==9 and all(len(v)==2 and {r['instance'] for r in v}=={1,2} for v in g.values())
 return sum(all(r['recall_at_2']==1 for r in v) for v in g.values())
task_lr_window=[{'lr':lr,'ring':task_count([r for r in central if r['lr']==lr and r['task']=='ring']),'xor':task_count([r for r in central if r['lr']==lr and r['task']=='xor']),'denominator':9} for lr in lrs]
assert [x['ring'] for x in task_lr_window]==[9,9,8,9,8]
assert [x['xor'] for x in task_lr_window]==[0,9,9,9,2]
rho_lr_bands=[{'rho':rho,'all_low_C_success_lrs':[lr for lr in lrs if count([r for r in main if r['C'] in low_cs and r['rho']==rho and r['lr']==lr])==[3,3]]} for rho in rhos]
assert rho_lr_bands[2]['all_low_C_success_lrs']==lrs[1:4]
assert rho_lr_bands[3]['all_low_C_success_lrs']==[lrs[1]]
assert rho_lr_bands[4]['all_low_C_success_lrs']==[]
stripe=[r for r in main if r['C'] in low_cs and r['rho'] in rhos[:4] and r['lr']==lrs[1]]
assert count(stripe)==[12,12] and len(stripe)==48 and all(r['recall_at_2']==1 for r in stripe)
lookup={(r['task'],r['instance'],r['C'],r['rho'],r['lr']):r['recall_at_2'] for r in main}
main_cs=sorted({r['C'] for r in main}); c_pairs=[]
for c1,c2 in zip(main_cs,main_cs[1:]):
 delta=[lookup[(r['task'],r['instance'],c2,r['rho'],r['lr'])]-r['recall_at_2'] for r in main if r['C']==c1]
 assert len(delta)==100
 c_pairs.append({'C_before':c1,'C_after':c2,'pairs':100,'unchanged':sum(d==0 for d in delta),'improved':sum(d>0 for d in delta),'decreased':sum(d<0 for d in delta)})
assert [[r[k] for k in ('unchanged','improved','decreased')] for r in c_pairs]==[[92,3,5],[93,2,5],[70,4,26],[60,9,31]]
instance_example=sorted([r for r in main if r['task']=='xor' and r['C']==.001 and r['rho']==1 and r['lr']==.0001],key=lambda r:r['instance'])
assert [r['recall_at_2'] for r in instance_example]==[0,1]
additional_patterns={'task_lr_window':task_lr_window,'rho_lr_bands':rho_lr_bands,'wide_lr_stripe':{'C':low_cs,'rho':rhos[:4],'lr':lrs[1],'passing_triples':12,'tested_triples':12,'perfect_saved_fits':48},'paired_C_changes':c_pairs,'instance_example':[{'job_id':r['job_id'],'instance':r['instance'],'recall_at_2':r['recall_at_2']} for r in instance_example]}
# Document authoring uses the bundled python-docx runtime; scientific plots are separate.
import sys, math
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

figs=['06_topk_success_regions.png','07_topk_two_line_crossovers.png']
assert all(sha(F/name)==P['figure_sha256'][name] for name in figs)
ratio=read(F/'ratio_coordinate_audit.json')
assert ratio['source_result_hashes']==hashes
levels=sorted({r['C'] for r in main})
planes={c:{(r['rho'],r['lr']) for r in main if r['C']==c and count([x for x in main if (x['C'],x['rho'],x['lr'])==(c,r['rho'],r['lr'])])==[1,1]} for c in levels}
assert [len(planes[c]) for c in levels]==[11,10,10,4,4]
assert len(planes[levels[3]] & planes[levels[4]])==1
cube=[]
for c in levels[3:]:
 for rho in [.1,1.]:
  vals=[[lookup[('ring',i,c,rho,lr)]*100 for lr in lrs[2:4]] for i in [1,2]]
  cube.append({'C':c,'rho':rho,'instances':vals,'means':[sum(v[j] for v in vals)/2 for j in [0,1]]})
assert [r['means'] for r in cube]==[[25,50],[100,75],[100,100],[25,75]]

# Read-only first-epoch audit. Logs were not hashed by the original completion manifest.
log_hashes={}
def first_log(job_id):
 paths=list((S/'jobs'/job_id/'logs').glob('*.jsonl'))
 assert len(paths)==1
 path=paths[0]
 with path.open(encoding='utf-8') as stream: entry=json.loads(next(stream))
 assert entry['epoch']==0 and entry['g']==entry['prox']['center']
 assert entry['C']==jobs[job_id]['config']['C'] and entry['rho']==jobs[job_id]['config']['rho']
 log_hashes[path.relative_to(S).as_posix()]=sha(path)
 return entry
fixed_C_logs=[first_log(f'dense_xor_128_i1_c{i}_r0_l1') for i in range(5)]
def unique_values(entries,key):
 return len({json.dumps(entry[key]) for entry in entries})
assert unique_values(fixed_C_logs,'g')==1 and unique_values(fixed_C_logs,'z')==5
ratio_log_counts={}
for task in ['ring','xor']:
 for inst in [1,2]:
  entries=[first_log(f'dense_{task}_128_i{inst}_c{i}_r{i}_l1') for i in range(5)]
  assert all(math.isclose(e['prox']['lambda'],.01,rel_tol=1e-12) for e in entries)
  ratio_log_counts[f'{task}_{inst}']=unique_values(entries,'g')
assert set(ratio_log_counts.values())=={5}
code_hashes={}
freeze=read(S/'freeze.json')
for name in ['training/admm.py','training/common.py','solvers/canonical.py']:
 rel='source_snapshot/src/deep_regularization/'+name
 assert sha(S/rel)==freeze['files'][rel]==sha(R/'src/deep_regularization'/name)
 code_hashes[rel]=sha(S/rel)
log_evidence={'scope':'Read-only current log inspection; original completion manifest did not hash logs','first_neural_g_unique_across_five_C':1,'first_z_unique_across_five_C':5,'first_center_unique_across_equal_ratio_settings':ratio_log_counts,'log_sha256':log_hashes,'matching_current_and_frozen_code_sha256':code_hashes}

D=Document(); sec=D.sections[0]
sec.page_width=Inches(11); sec.page_height=Inches(8.5)
sec.top_margin=sec.bottom_margin=Inches(.55)
sec.left_margin=sec.right_margin=Inches(.7)
sec.header_distance=sec.footer_distance=Inches(.3)
CW=9.6
for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
 st=D.styles[name]; st.font.name='Arial'; st.font.color.rgb=RGBColor(0,0,0)
 st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Arial')
 st.paragraph_format.space_after=Pt(7)
 st.paragraph_format.line_spacing=1.13
D.styles['Normal'].font.size=Pt(11)
D.styles['Title'].font.size=Pt(23); D.styles['Title'].font.bold=True
D.styles['Subtitle'].font.size=Pt(10.5); D.styles['Subtitle'].font.italic=False
for border in list(D.styles.element.iter(qn('w:pBdr'))): border.getparent().remove(border)
for n,size in [('Heading 1',17),('Heading 2',12.5)]:
 D.styles[n].font.size=Pt(size); D.styles[n].font.bold=True
 D.styles[n].paragraph_format.space_before=Pt(7)
 D.styles[n].paragraph_format.keep_with_next=True
D.styles['Caption'].font.size=Pt(9.5); D.styles['Caption'].font.italic=False
D.core_properties.title='Joint parameter effects on Top K feature recovery'
D.core_properties.subject='Joint C rho and learning rate analysis with original English plots'
D.core_properties.author='Deep Regularization research project'
D.core_properties.keywords='Top-K, Recall@2, C, rho, learning rate, saved evidence'

def p(text,style=None,bold=False):
 x=D.add_paragraph(style=style); run=x.add_run(text); run.bold=bold
 return x

next_page=False
def h(text):
 global next_page
 heading=D.add_heading(text,level=1)
 if next_page: heading.paragraph_format.page_break_before=True
 next_page=False
def sub(text): D.add_heading(text,level=2)
def page():
 global next_page
 next_page=True
def caption(text): p(text,'Caption')
def fig(name,width=9.0):
 x=D.add_paragraph(); x.paragraph_format.space_after=Pt(2)
 x.alignment=WD_ALIGN_PARAGRAPH.CENTER
 x.add_run().add_picture(str(F/name),width=Inches(width))

def table(headers,data,widths):
 t=D.add_table(rows=1,cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=False
 for i,w in enumerate(widths):t.columns[i].width=Inches(CW*w)
 for ri,values in enumerate([headers]+data):
  row=t.rows[0] if ri==0 else t.add_row()
  trPr=row._tr.get_or_add_trPr(); noSplit=OxmlElement('w:cantSplit');trPr.append(noSplit)
  if ri==0: trPr.append(OxmlElement('w:tblHeader'))
  for ci,value in enumerate(values):
   cell=row.cells[ci];cell.width=Inches(CW*widths[ci]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   tcPr=cell._tc.get_or_add_tcPr()
   shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'203D52' if ri==0 else ('F2F5F7' if ri%2 else 'FFFFFF'));tcPr.append(shade)
   margins=OxmlElement('w:tcMar')
   for side in ['top','left','bottom','right']:
    el=OxmlElement('w:'+side);el.set(qn('w:w'),'85' if side in ['top','bottom'] else '100');el.set(qn('w:type'),'dxa');margins.append(el)
   tcPr.append(margins)
   para=cell.paragraphs[0];para.paragraph_format.space_after=Pt(0);para.paragraph_format.line_spacing=1.08
   run=para.add_run(str(value));run.font.size=Pt(10);run.bold=ri==0
   run.font.color.rgb=RGBColor.from_string('FFFFFF' if ri==0 else '000000')
  row.height=None
 borders=OxmlElement('w:tblBorders')
 for side in ['top','left','bottom','right','insideH','insideV']:
  el=OxmlElement('w:'+side);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
 t._tbl.tblPr.append(borders)
 gap=D.add_paragraph();gap.paragraph_format.line_spacing=Pt(2);gap.paragraph_format.space_after=Pt(3)
 return t

def mr(text):
 r=OxmlElement('m:r');t=OxmlElement('m:t');t.text=text;r.append(t);return r

def expr(parent,parts):
 for part in parts:
  if isinstance(part,str):parent.append(mr(part))
  else:
   kind,a,b=part;node=OxmlElement('m:'+kind)
   tags=('num','den') if kind=='f' else ('e','sup' if kind=='sSup' else 'sub')
   for tag,value in zip(tags,[a,b]):
    child=OxmlElement('m:'+tag);expr(child,value if isinstance(value,list) else [value]);node.append(child)
   parent.append(node)

def equation(parts):
 para=D.add_paragraph();para.paragraph_format.space_after=Pt(8)
 om=OxmlElement('m:oMathPara');o=OxmlElement('m:oMath');expr(o,parts);om.append(o);para._p.append(om)

header=sec.header.paragraphs[0];header.text='DEEP REGULARIZATION  |  JOINT PARAMETER EVIDENCE'
header.runs[0].font.size=Pt(9);header.runs[0].font.color.rgb=RGBColor(0,0,0)
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
footer.add_run('2026-10-30  ·  ')
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
for r in footer.runs:r.font.size=Pt(9)

# English report with the original English figure assets unchanged.
p('Joint parameter effects on\nTop K feature recovery','Title')
p('Research update 30 October 2026   dense_grid_20261029_v1','Subtitle')
p('C, rho and learning rate jointly determine the final Top-K result under the fixed training budget. The lower-C success region is broader; at higher C, its location changes and the rho–learning-rate interaction can reverse.',bold=True)
h('1  Read the parameters as one update system')
p('The original objective minimizes supervised loss plus the RatioNorm penalty, subject to z = g(θ,s). C changes that objective. Rho and learning rate η govern the finite procedure used to approach it. Research success is evaluated only by feature recovery from the final effective gate g.')
equation(['Objective: L(θ,s) + C R(z),    z = g(θ,s)'])
equation(['Neural objective: L(θ,s) + ',('f','ρ','2'),('sSup','‖g − z + u‖','2')])
equation(['Auxiliary update: z ← ',('sSub','prox',[('f','C','ρ'),'R']),'(g + u),    u ← u + g − z'])
table(['Coordinate','Role in the update','Implication for Top-K'],[
 ['α = C/rho','Regularization coefficient in the auxiliary prox','Changes the auxiliary solution preference; does not guarantee monotonic recovery.'],
 ['rho','Neural consensus weight; also changes α when C is fixed','Equal α does not imply equal neural coupling or equal trajectories.'],
 ['η  learning rate','Adam response to supervised and consensus gradients','Affects finite training; η·rho is not an exact effective step size.']],[.16,.38,.46])
p('The coordinates (C/rho, rho, η) expose these roles but retain three dimensions. Varying rho at fixed C/rho also changes C and the original objective; this is not a pure rho comparison under one fixed objective.','Caption')
sub('Scope and metric')
p('The main grid contains 125 triples × four instances = 500 evaluations, plus 36 upper-C checks: 428 new trainings and 108 verified reuses. Every fit uses 120 epochs. Ring and XOR each have two previously observed p128 datasets, with initialization tied to the instance.')
caption('Top-K accuracy means Recall@2, the fraction of the two true features recovered among the two selected features. A run scores 0%, 50% or 100%. Unless specified otherwise, a passing triple requires 100% on all four instances. Configuration counts are not independent repetitions or success probabilities.')

page();h('2  C changes the successful region')
p('The original success-region plot shows where rho and learning rate work jointly across the tested C values. The groups summarize the measured grid; they are not theoretical breakpoints.')
fig(figs[0],9.0)
caption('Figure 1. Original plot, unchanged. Each cell counts C values passing the four-instance criterion. Axes show log10 values. In the outlined nine rho/lr pairs, lower C passes 26/27 triples and higher C passes 5/18.')
table(['C','0.001','0.003162','0.01','0.03162','0.1'],[['Passing triples','11 / 25','10 / 25','10 / 25','4 / 25','4 / 25']],[.20,.16,.16,.16,.16,.16])
p('Each low-C plane has one connected patch of passing grid cells. C≈0.03162 has four isolated cells; C=0.1 has a three-cell strip and one separate cell. The two higher-C planes share only one passing location despite both passing 4/25.')
caption('Connectivity refers only to neighboring tested levels. The sole outlined low-C exception is C=0.01, rho=0.1, η=0.001: Ring instance 1 scores 50%, while the other three score 100%. A zero cell does not mean every constituent run has zero recovery.')

page();h('3  The same parameter change can help or hurt')
p('The original interaction plot illustrates why one tuning direction cannot describe the whole grid. Each panel fixes one parameter and compares the same change under two values of another parameter.')
fig(figs[1],9.1)
caption('Figure 2. Original plot, unchanged. Means use two datasets. Lines join selected measured endpoints; intermediate settings are omitted. The table preserves all six per-instance responses plotted here.')
table(['Controlled change','Other setting','Instance 1','Instance 2','Mean'],[
 ['Ring: rho 0.1 → 1; η=0.001','C=0.03162','0% → 100%','50% → 100%','25% → 100%'],
 ['Same change','C=0.1','100% → 0%','100% → 50%','100% → 25%'],
 ['Ring: η 0.001 → 0.01; rho=0.1','C=0.03162','0% → 100%','50% → 100%','25% → 100%'],
 ['Same change','C=0.1','100% → 50%','100% → 100%','100% → 75%'],
 ['XOR: η 0.0003162 → 0.01; C=0.1','rho=0.1','100% → 0%','100% → 50%','100% → 25%'],
 ['Same change','rho=1','0% → 100%','50% → 100%','25% → 100%']],[.35,.14,.17,.17,.17])

page();h('4  The interaction itself changes with C')
p('A complete 2×2×2 Ring contrast makes the three-way dependence explicit. Here learning rate increases from 0.001 to approximately 0.003162, a different endpoint from the middle panel of Figure 2. Each row fixes C and rho.')
table(['C','rho','Instance 1','Instance 2','Mean','Mean change'],[[f"{r['C']:.4g}",f"{r['rho']:g}"]+[' → '.join(f'{v:g}%' for v in x) for x in r['instances']]+[' → '.join(f'{v:g}%' for v in r['means']),f"{r['means'][1]-r['means'][0]:+g} pp"] for r in cube],[.14,.10,.20,.20,.21,.15])
p('At C≈0.03162, increasing rho changes the learning-rate effect from +25 to −25 percentage points, a difference of −50. At C=0.1, it changes that effect from 0 to +50, a difference of +50. Each instance separately has these same −50 and +50 differences-in-differences.',bold=True)
p('Thus the rho–learning-rate interaction depends on C. The update equations explain why such coupling is possible; they do not identify the optimization mechanism behind every failed trajectory.')
sub('Changing coordinates does not remove the dependence')
p('Let α=C/rho. If α and learning rate were sufficient to determine recovery, changing rho while preserving them would leave the outcome unchanged. Across all comparable main-grid slices, 84 of 140 within-instance trajectories vary; 254 of 600 cross-rho pairs have different Recall@2.')
table(['XOR at α=0.01 and η=0.001','C','rho','Instance 1','Instance 2'],[
 ['Lower rho','0.001','0.1','100%','100%'],['Higher rho','0.1','10','0%','0%']],[.40,.15,.15,.15,.15])
p('Both instances fall from complete recovery to zero. This rejects sufficiency of the ratio and learning rate alone. It does not isolate rho causally: C and the original objective change along this fixed-ratio direction.')
caption('The transformed grid is a diagonal band: 125 observed cells out of 225 combinations of nine α levels, five rho levels and five learning rates. Only α=0.01 covers all five rho values. Missing cells are not interpolated, and overlapping pairs are not independent repetitions.')

page();h('5  Test simple ratio and compensation hypotheses')
p('The code and saved logs support the parameter roles. Stronger claims about monotonic recovery or proportional compensation require separate checks against Top-K results; they do not follow from those roles.')
table(['Simplifying hypothesis','Exhaustive main-grid evidence','Assessment'],[
 ['α and η alone determine recovery','254 of 600 pairs with equal α and η differ across rho.','Not sufficient'],
 ['Increasing α always helps at fixed rho and η','400 adjacent pairs: 18 improve, 67 decline, 315 tie. Of 100 curves, 14 both rise and fall.','No uniform monotonic direction'],
 ['Equal α and β=η·rho preserve the result','166 of 400 pairs matching both combinations differ across rho.','Not an exact equivalence'],
 ['Lower η always compensates for higher rho','Of 76 initial declines at fixed α, lowering η improves 34, ties 34 and worsens 8. Only 27 regain baseline or better.','Sometimes helpful, not guaranteed']],[.29,.51,.20])
caption('Every pair fixes task, data and initialization identity. Adjacent changes are one grid level, a factor of √10. The compensation check holds α fixed, so raising rho also raises C. Counts share instances and endpoints and are descriptive, not independent trials.')
sub('A direct counterexample to proportional equivalence')
table(['XOR setting','C','rho','η','Instance 1','Instance 2'],[
 ['Before scaling','0.01','0.1','0.0003162','100%','100%'],
 ['After scaling','0.03162','0.3162','0.0001','0%','0%']],[.22,.15,.15,.20,.14,.14])
p('Both rows have α=0.1 and β≈0.00003162, yet both instances change from perfect to zero recovery. Matching the auxiliary coefficient and the learning-rate–rho product does not preserve the final Top-K outcome.')
sub('What remains consistent with the joint view')
p('At fixed α, 106 of 256 adjacent rho×η rectangles have a nonzero interaction contrast: 54 positive and 52 negative. Along this direction, C scales with rho. This confirms non-additivity in the transformed coordinates, not a pure rho effect at fixed C or a global compensation rule.')
caption('These checks use the 500 main-grid evaluations only. The 36 upper-C checks are excluded. Full values, job identities and paired differences are recorded in ratio_coordinate_audit.json. Displayed parameter values are rounded.')

page();h('6  Task differences determine the common window')
p('Within C={0.001,0.003162,0.01} and rho={0.1,0.3162,1}, Ring tolerates more tested learning rates than XOR. Each learning rate below has nine combinations of C and rho. Passing here requires both instances of the named task to recover perfectly.')
table(['Learning rate η','Ring passing combinations','XOR passing combinations'],[[f"{r['lr']:.4g}",f"{r['ring']} / 9",f"{r['xor']} / 9"] for r in task_lr_window],[.30,.35,.35])
p('At η=0.0001, Ring passes 9/9 combinations while XOR passes none. All three intermediate rates pass 9/9 on XOR. A smaller learning rate therefore does not automatically improve feature recovery; zero jointly passing combinations still allows individual successful runs.')
sub('The shared learning-rate window narrows at larger rho')
table(['rho','Learning rates passing at all three low C values and all four instances'],[[f"{r['rho']:.4g}",', '.join(f"{v:.4g}" for v in r['all_low_C_success_lrs']) or 'None among the tested values'] for r in rho_lr_bands[2:]],[.16,.84])
p('At η≈0.0003162, the three low C values × rho={0.1,0.3162,1,3.162} pass 12/12 triples, covering 48/48 saved fits with perfect recovery.',bold=True)
p('The narrower window at rho≈3.162 is consistent with a local compensation intuition, but rho=10 has no shared successful rate. The exhaustive checks on page 5 show why this cannot be promoted to an inverse scaling law.')
sub('Why the grid contains values such as 0.03162')
p('Each axis advances by 0.5 on a log10 scale, so neighboring values differ by √10. The value 0.03162 is approximately 10 to the power −1.5, the geometric midpoint of 0.01 and 0.1. It samples a scale interval; it is not a theoretically known optimum.')
caption('The window is an exploratory description of discrete measured settings. It does not promote a default or guarantee recovery on new inputs, other dimensions or another training budget.')

page();h('7  Low C plateaus coexist with local reversals')
p('The following comparisons fix task, instance, rho and learning rate and change only C. Each row contains 100 pairs: two tasks × two instances × five rho values × five learning rates.')
table(['C before → after','Unchanged','Improved','Declined'],[[f"{r['C_before']:.4g} → {r['C_after']:.4g}",str(r['unchanged']),str(r['improved']),str(r['decreased'])] for r in c_pairs],[.40,.20,.20,.20])
p('The first two low-C changes leave 92/100 and 93/100 recovery values unchanged. Declines become more frequent at higher C. However, unchanged values include persistent failures; a plateau is not necessarily successful and does not imply identical model states.')
sub('One slice falls and then recovers')
table(['Ring at rho=0.1 and η=0.001','0.001','0.003162','0.01','0.03162','0.1','0.3162*'],[['Mean Recall@2','100%','100%','75%','25%','100%','100%']],[.28,.12,.12,.12,.12,.12,.12])
caption('*The last C value belongs to the upper-C extension. All means use the same two Ring instances.')
p('The wider low-C success region does not mean that lowering C always helps at a fixed rho and learning rate. This measured slice contains both decline and improvement as C increases.')
sub('An average can conceal opposite instance outcomes')
table(['XOR setting','Instance 1','Instance 2','Mean'],[['C=0.001; rho=1; η=0.0001','0%','100%','50%']],[.49,.17,.17,.17])
p('A mean of 50% here does not mean that each instance recovers one feature: one recovers neither, the other recovers both. Each dataset uses a different initialization seed, so these results do not separate data difficulty from initialization effects.')
caption('All paired comparisons reuse the same observed instances. They describe the saved grid rather than independent replication or statistical significance.')

page();h('8  Confirmed structure and remaining limits')
p('The evidence supports a joint success-region view. C changes the compatible rho and learning-rate settings; rewriting the coordinates as C/rho, rho and η retains that dependence. A single ratio, a uniform tuning direction or a simple product does not summarize the measured outcomes.',bold=True)
table(['Tested boundary','Remaining coverage','Four-instance passing triples'],[
 ['rho=10','Five main-grid C values × five learning rates','0 / 25'],
 ['η=0.0001','Five main-grid C values × five rho values','0 / 25'],
 ['C≈0.3162','Three predeclared rho values × three learning rates','0 / 9']],[.20,.55,.25])
caption('These zeros mean no triple passes all four instances; individual runs can still reach 100%. The upper-C check is nine combinations, not a complete extra grid plane.')
sub('Saved logs agree with the update roles')
p('For XOR instance 1 at rho=0.1 and η≈0.0003162, the first neural-block g is identical across five C values, while the first auxiliary z has five distinct values. Along α≈0.01, each of the four task–instance groups has five distinct first prox centers across rho. Equal coefficients do not preserve the prox input.')
caption('This is a separate read-only log check, with hashes recorded in the report audit. The original completion manifest did not directly hash these logs. The check supports implementation consistency, not a full causal explanation of final Top-K failures.')
sub('Limits of the conclusion')
p('The scope is p128, 120 epochs and two previously observed datasets per task. The 428 new trainings and 108 reuses are not 536 independent datasets. Post hoc windows and contrasts are exploratory evidence, not fresh confirmation. We have not established generalization to higher dimensions, a continuous guaranteed interval, statistical significance or a recovery theorem.')
sub('Evidence and reproduction')
p('Original evidence: results/studies/dense_grid_20261029_v1/ contains study.json, summary.json, completion.json and the accepted jobs/ and reused_jobs/ results. All 536 rows were checked against saved outputs, accepted identities and hashes. No training or frozen-result edits were added.','Caption')
p('Derived evidence: results/figures/dense_topk_lines_20261030/ contains the unchanged original plots 06 and 07, claim_report_provenance.json and ratio_coordinate_audit.json. The report retains the joint analysis while preserving the original English plot assets.','Caption')

assert ratio['metadata']['source_freeze_sha256']==P['freeze_sha256']
assert all(sha(F/name)==P['figure_sha256'][name] for name in figs)
assert ratio['equal_alpha_fixed_lr']['all_pairs']['overall']=={'denominator':600,'increase':16,'decrease':238,'equal':346}
assert ratio['fixed_rho_alpha_trends']['adjacent_pairs']['overall']=={'denominator':400,'increase':18,'decrease':67,'equal':315}
assert ratio['equal_alpha_beta']['all_pairs']['overall']=={'denominator':400,'increase':15,'decrease':151,'equal':234}
assert ratio['compensation_adjacent']['overall']['rho_loss_subset']=={'denominator':76,'lower_lr_improves':34,'lower_lr_ties':34,'lower_lr_worsens':8,'fully_recovers_baseline_or_better':27,'still_below_baseline':49}
assert ratio['rho_lr_interaction_fixed_alpha']['nonzero_adjacent']==106
assert sha(S/'summary.json')==P['summary_sha256'] and sha(S/'completion.json')==P['completion_sha256']
assert all(sha(S/r)==v for r,v in hashes.items())
if '--finalize' not in sys.argv:D.save(OUT)
audit={'scope':'Saved-result English joint-parameter report with original plots; no new training','verified_rows':536,'report_sections':8,'counts':counts,'additional_patterns':additional_patterns,'contrasts':contrasts,'C_slice':{'C':cs,'mean_percent':means},'joint_C_plane_counts':[len(planes[c]) for c in levels],'high_C_success_overlap':1,'three_way_contrast':cube,'first_epoch_structure_evidence':log_evidence,'ratio_coordinate_audit_sha256':sha(F/'ratio_coordinate_audit.json'),'freeze_sha256':P['freeze_sha256'],'completion_sha256':P['completion_sha256'],'summary_sha256':P['summary_sha256'],'source_result_hashes':hashes,'figure_sha256':{n:sha(F/n) for n in figs},'docx_sha256':sha(OUT),'builder_sha256':sha(Path(__file__))}
if '--finalize' in sys.argv:
 from pypdf import PdfReader
 audit['report_sha256']=sha(PDF);audit['pdf_pages']=len(PdfReader(PDF).pages)
 assert audit['pdf_pages']==8
 audit['rendering']='Microsoft Word PDF export; page PNGs visually reviewed'
(F/'claim_report_provenance.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'docx':str(OUT),'verified_rows':536,'report_sections':8,'pdf_finalized':'--finalize' in sys.argv},ensure_ascii=False))

