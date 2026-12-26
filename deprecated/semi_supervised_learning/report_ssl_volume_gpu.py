"""CPU rebuild of the frozen 2048-D SSL-volume experiment, including absent cells."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch  # Workstation native library ordering.
import numpy as np

from .diagnose_xy_bootstrap_pools import labels_from_coordinates

NAMES=('flow_real','flow_replay','flow_raw4','flow_raw16','flow_ssl4','flow_ssl16','ce_real','ce_fix16')
LABELS=dict(zip(NAMES,('Flow original','Flow real replay','Flow raw 4n','Flow raw 16n',
                      'Flow confidence 4n','Flow confidence 16n','CE original','CE FixMatch 16n')))


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def csv_write(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def require_complete(summary):
    if not (summary['status']=='complete' and summary['candidates']==864 and
            summary['selected_conditions']==288 and summary['fully_paired_cases']==36):
        raise RuntimeError('Full 864-candidate, 288-condition, 36-case acceptance is incomplete')


def check_readout(row,support):
    score=np.asarray(row['scores']);gate=np.asarray(row['gate']);a=np.asarray(row['A'])
    assert score.shape==gate.shape==a.shape==(2048,)
    assert np.isfinite(score).all() and np.isfinite(gate).all() and np.isfinite(a).all()
    np.testing.assert_allclose(score,a*np.abs(gate),rtol=2e-7,atol=2e-8)
    order=np.argsort(-score,kind='stable');ranks=np.empty(2048,dtype=int);ranks[order]=np.arange(1,2049)
    assert ranks[support].tolist()==row['truth_ranks'] and order[:2].tolist()==row['top2']
    assert row['top2_hits']==int((ranks[support]<=2).sum())
    noise=score.copy();noise[support]=-np.inf
    gap=float(score[support].min()-noise.max())
    np.testing.assert_allclose(gap,row['weakest_truth_minus_strongest_noise'],rtol=1e-5,atol=1e-7)
    return gap/max(float(noise.max()),1e-12)


def checkpoint_check(path,expected,row):
    assert digest(path)==expected
    state=torch.load(path,map_location='cpu',weights_only=False)
    sd=state['model'];g=sd['backbone.gate'];weight=sd['backbone.endpoint.0.weight']
    assert weight.shape==(128,2048*32+17) and state['step']==6000
    a=weight[:,:2048*32].reshape(128,2048,32).norm(dim=(0,2))
    np.testing.assert_allclose(g.numpy(),row['gate'],rtol=0,atol=0)
    np.testing.assert_allclose(a.numpy(),row['A'],rtol=2e-5,atol=2e-6)
    np.testing.assert_allclose((a*g.abs()).numpy(),row['scores'],rtol=2e-5,atol=2e-6)
    np.testing.assert_allclose(state['z'].numpy(),row['z'],rtol=0,atol=0)
    np.testing.assert_allclose(state['u'].numpy(),row['dual'],rtol=0,atol=0)


def build(root,output,audit=True):
    torch.set_num_threads(1);output.mkdir(parents=True,exist_ok=True)
    protocol=read(root/'protocol.json');cells=read(root/'cells.json')
    for path,expected in protocol.get('sources',{}).items():assert digest(Path(path))==expected,'Frozen training source changed'
    reused=0
    reuse_file=root/'reuse-manifest.json'
    if not reuse_file.exists():reuse_file=root/'reuse-from-v2.json'
    if reuse_file.exists():
        receipt=read(reuse_file);assert receipt['mathematical_contract_unchanged']
        if receipt.get('requires_cuda_noise_equivalence'):assert read(root/'cuda-noise-storage.json')['passed']
        assert digest(root/'protocol.json')==receipt['current_protocol_sha256']
        for item in receipt['files']:
            assert digest(Path(item['source']))==digest(Path(item['target']))==item['sha256']
        reused=receipt['reused_candidates']
    assert protocol['dimension']==2048 and protocol['conditions']==list(NAMES) and len(cells)==36
    assert protocol['extra_observed_x']==0
    ranks=[];costs=[];qualities=[];selections=[];missing=[];checks=[];predictions=[];views=[]
    candidates_done=0
    for cell in cells:
        folder=root/cell['name'];assert digest(Path(cell['path']))==cell['sha256']
        with np.load(cell['path'],allow_pickle=False) as d:
            perm=d['permutation'];support=d['support'];y=d['y'];raw=d['x']
            columns=[int(np.flatnonzero(perm==j)[0]) for j in (0,1)]
            assert np.array_equal(labels_from_coordinates(cell['task'],raw[:,:2]),y)
            assert set(support.tolist())==set(columns)
            assert not set(d['train'])&set(d['val']) and not (set(d['train'])|set(d['val']))&set(d['test'])
            real_rows=len(d['train']);fit=d['train'];valid=d['val']
        base=dict(task=cell['task'],seed=cell['seed'],fold=cell['fold'])
        # Same fixed post-selection diagnostic view as x_only_evaluation; never filters training rows.
        std=torch.from_numpy(raw[fit][:,perm]).std(0).clamp_min(1e-6).numpy()
        view_noise=torch.randn((len(valid),2048),generator=torch.Generator().manual_seed(287)).numpy()
        coordinates=raw[valid,:2]+.02*std[columns]*view_noise[:,columns]
        inside=(np.abs(coordinates)<=1).all(1)
        changed=labels_from_coordinates(cell['task'],coordinates)!=y[valid]
        views.append(dict(**base,rows=len(valid),label_changed=int(changed.sum()),in_box_rows=int(inside.sum()),
                          label_changed_in_box=int((changed&inside).sum()),scale=.02,noise_seed=287,
                          usage='post-hoc formula diagnostic only; not a selection or training filter'))
        for name in NAMES:
            records=[]
            for ci in range(3):
                path=folder/f'{name}-c{ci}.json'
                if not path.exists():continue
                r=read(path);assert r['condition']==name and r['c_index']==ci and r['z_updates']==188
                assert np.isfinite(r['validation_loss']) and r['validation_loss']==r['rounds'][-1]['validation_loss']
                assert [v['step'] for v in r['rounds']]==[0,2000,4000,6000]
                for row in r['rounds']:check_readout(row,support)
                if audit:checkpoint_check(folder/r['checkpoint'],r['checkpoint_sha256'],r['rounds'][-1])
                checks.append(dict(case=cell['name'],condition=name,c_index=ci,checkpoint_sha256=r['checkpoint_sha256'],
                                   checkpoint_audited=audit))
                records.append(r);candidates_done+=1
            chosen_path=folder/f'{name}.json';evaluation_path=folder/f'{name}-x-only.json'
            if len(records)!=3 or not chosen_path.exists() or not evaluation_path.exists():
                missing.append(dict(case=cell['name'],condition=name,candidates=len(records)));continue
            chosen=read(chosen_path);best=min(records,key=lambda r:r['validation_loss'])
            assert chosen['c_index']==best['c_index'] and chosen['selected_c']==best['c']
            hit=best['rounds'][-1]['top2_hits']==2;covered=any(r['rounds'][-1]['top2_hits']==2 for r in records)
            selections.append(dict(**base,condition=name,c_index=best['c_index'],c=best['c'],
                actual=int(hit),any_candidate=int(covered),covered_not_selected=int(covered and not hit),
                ever_selected_hit=int(any(r['top2_hits']==2 for r in best['rounds'])),
                late_lost=int(not hit and any(r['top2_hits']==2 for r in best['rounds'][:-1]))))
            for row in best['rounds']:
                original=dict(zip(support,row['truth_ranks']))
                ranks.append(dict(**base,condition=name,step=row['step'],c=best['c'],c_index=best['c_index'],
                    truth0_rank=original[columns[0]],truth1_rank=original[columns[1]],
                    truth0_model_column=columns[0],truth1_model_column=columns[1],
                    worse_rank=max(row['truth_ranks']),both_top2=int(row['top2_hits']==2),
                    score_gap=row['weakest_truth_minus_strongest_noise'],normalized_gap=check_readout(row,support)))
            costs.append(dict(**base,condition=name,c=best['c'],c_index=best['c_index'],
                search_seconds=sum(r['seconds'] for r in records),selected_seconds=best['seconds'],
                peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in records),
                pool_size=best['pool_size'],**best['usage']))
            evaluation=read(evaluation_path);assert evaluation['selected_checkpoint_sha256']==best['checkpoint_sha256']
            for split in ('inner','outer'):predictions.append(dict(**base,condition=name,split=split,**evaluation[split]))
        if (folder/'pool.json').exists():
            meta=read(folder/'pool.json');assert digest(folder/'pool.pt')==meta['sha256']
            pool=torch.load(folder/'pool.pt',map_location='cpu',weights_only=False)
            sx=pool['x'].numpy();p=pool['flow_probabilities'].numpy()
            assert sx.shape==(16*real_rows,2048) and np.isfinite(sx).all()
            np.testing.assert_allclose(p.sum(1),1.,rtol=1e-5,atol=1e-6)
            assert np.array_equal(pool['flow_labels'].numpy(),p.argmax(1))
            assert np.array_equal(pool['flow_mask'].numpy(),p.max(1)>=.95)
            for volume in (4,16):
                n=volume*real_rows;xy=sx[:n,columns];oracle=labels_from_coordinates(cell['task'],xy)
                inside=(np.abs(xy)<=1).all(1);cond=pool['condition_y'][:n].numpy()
                teacher=pool['flow_labels'][:n].numpy();accept=pool['flow_mask'][:n].numpy().astype(bool)
                count=int(inside.sum());accepted=int((inside&accept).sum())
                qualities.append(dict(**base,volume=volume,rows=n,accepted=int(accept.sum()),
                    accepted_class0=int(((teacher==0)&accept).sum()),accepted_class1=int(((teacher==1)&accept).sum()),
                    true_coordinates_in_box=count,condition_agree_in_box=int(((cond==oracle)&inside).sum()),
                    teacher_agree_in_box=int(((teacher==oracle)&inside).sum()),accepted_in_box=accepted,
                    accepted_correct_in_box=int(((teacher==oracle)&inside&accept).sum()),
                    entry_outside_box=float((np.abs(sx[:n])>1).mean())))
    case_keys={(c['task'],c['seed'],c['fold']) for c in cells}
    paired={key for key in case_keys if {r['condition'] for r in selections if (r['task'],r['seed'],r['fold'])==key}==set(NAMES)}
    summary=dict(status='complete' if not missing else 'partial' if candidates_done else 'awaiting_GPU',
        expected_candidates=864,candidates=candidates_done,selected_conditions=len(selections),missing=missing,
        fully_paired_cases=len(paired),
        reused_candidates=reused,
        checkpoint_audited=audit,independent_seeds=3,data_and_model_seed_coupled=True,results=[],paired_changes=[])
    final=[r for r in ranks if r['step']==6000]
    for task in ('ring','xor'):
        for name in NAMES:
            group=[r for r in final if r['task']==task and r['condition']==name]
            if not group:continue
            dg=[r for r in selections if r['task']==task and r['condition']==name]
            summary['results'].append(dict(task=task,condition=name,cases=len(group),both_top2=sum(r['both_top2'] for r in group),
                mean_worse_rank=float(np.mean([r['worse_rank'] for r in group])),
                seed_counts={str(s):[sum(r['both_top2'] for r in group if r['seed']==s),sum(r['seed']==s for r in group)] for s in range(3)},
                covered_not_selected=sum(r['covered_not_selected'] for r in dg),late_lost=sum(r['late_lost'] for r in dg)))
            reference='ce_real' if name.startswith('ce_') else 'flow_real'
            lookup={(r['seed'],r['fold']):r for r in final if r['task']==task and r['condition']==reference}
            pairs=[(r,lookup[(r['seed'],r['fold'])]) for r in group if (r['seed'],r['fold']) in lookup]
            summary['paired_changes'].append(dict(task=task,condition=name,reference=reference,pairs=len(pairs),
                gained=sum(a['both_top2']>b['both_top2'] for a,b in pairs),lost=sum(a['both_top2']<b['both_top2'] for a,b in pairs)))
    for name,rows in [('rankings',ranks),('costs-and-effective-volume',costs),('pool-quality',qualities),
                      ('c-selection',selections),('x-only-predictions',predictions),('source-checks',checks),
                      ('real-inner-view-label-stability',views)]:csv_write(output/f'{name}.csv',rows)
    write(output/'summary.json',summary)
    lines=['# 2048维单轮合成扩样：排名结果','',
        f"状态：{summary['status']}；完成 {candidates_done}/864 候选、{len(selections)}/288 条件。三数据seed各六Fold，seed与模型初始化耦合。",'',
        f"其中 {reused} 候选经数学合同、数据身份及逐文件哈希核对后复用；仅显存缓存回收实现变化，训练方法与预算不变。成本CSV是各候选搜索耗时，不含共同预热、生成及失败/核验开销。",'',
        'C只按终点真实内层原生损失选择；不按真值挑C或挑早期最佳。Flow置信适配为冻结教师，CE参考为动态伪标签表格适配；不是原版图像FixMatch复现。', '',
        '| 方法 | Ring 双真值Top-2 | XOR 双真值Top-2 |','| --- | ---: | ---: |']
    for name in NAMES:
        cells_text=[]
        for task in ('ring','xor'):
            g=[r for r in summary['results'] if r['task']==task and r['condition']==name]
            cells_text.append(f"{g[0]['both_top2']}/{g[0]['cases']}" if g else '未完成')
        lines.append(f"| {LABELS[name]} | {' | '.join(cells_text)} |")
    lines+=['','分母不足18表示缺格，不作为完整阶段结论。每Fold名次与所选C在[rankings.csv](rankings.csv)，访问/接受量在[costs-and-effective-volume.csv](costs-and-effective-volume.csv)。', '',
        '仅X预测与去噪验证损失分列；外层仅评价，不参与训练、教师或C选择。生成池标签一致性用已知真值公式事后诊断，未反馈训练。最终模型/Z/u保留，未保留各候选终点优化器；中间点保存完整逐列评分，未保存全部中间权重。']
    if paired:
        plot(output,[r for r in ranks if (r['task'],r['seed'],r['fold']) in paired],
             [r for r in costs if (r['task'],r['seed'],r['fold']) in paired])
        lines+=['','以下图仅使用八条件均已完成的共同Fold；未跑任务留空，不按零分绘制。']
        lines+=['','![训练中的真值排名](rank-trajectories.png)','', '![扩样量与排名](volume-effects.png)',
                '', '![实际访问与接受的合成行](effective-volume.png)']
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ('status','candidates','selected_conditions','results')},ensure_ascii=False))
    return summary


def plot(output,ranks,costs):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ti,task in enumerate(('ring','xor')):
        if not any(r['task']==task for r in ranks):
            for ax in axes[ti]:ax.text(.5,.5,'Not yet available',transform=ax.transAxes,ha='center')
        for name in NAMES:
            group=[r for r in ranks if r['task']==task and r['condition']==name]
            if not group:continue
            steps=(0,2000,4000,6000)
            for col,key in enumerate(('both_top2','worse_rank')):
                means=[np.mean([r[key] for r in group if r['step']==s]) for s in steps]
                axes[ti,col].plot(steps,means,marker='o',label=LABELS[name])
        axes[ti,0].set(title=task.upper()+' both true features in Top-2',xlabel='Y updates',ylabel='Fold fraction',ylim=(-.03,1.03))
        axes[ti,1].set(title=task.upper()+' worse true-feature rank',xlabel='Y updates',ylabel='Mean rank',yscale='log')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=8)
    fig.savefig(output/'rank-trajectories.png',dpi=160);fig.savefig(output/'rank-trajectories.svg');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    final=[r for r in ranks if r['step']==6000]
    for ti,task in enumerate(('ring','xor')):
        if not any(r['task']==task for r in final):axes[ti].text(.5,.5,'Not yet available',transform=axes[ti].transAxes,ha='center')
        for names,label in ((('flow_real','flow_raw4','flow_raw16'),'Raw condition pairs'),
                            (('flow_real','flow_ssl4','flow_ssl16'),'Confidence adaptation')):
            values=[]
            for name in names:
                group=[r['both_top2'] for r in final if r['task']==task and r['condition']==name]
                values.append(float(np.mean(group)) if group else np.nan)
            axes[ti].plot((0,4,16),values,marker='o',label=label)
        axes[ti].set(title=task.upper(),xlabel='Synthetic pool / real training n',ylabel='Both in Top-2 (Fold fraction)',ylim=(-.03,1.03));axes[ti].legend(fontsize=8)
    fig.savefig(output/'volume-effects.png',dpi=160);fig.savefig(output/'volume-effects.svg');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    names=('flow_raw4','flow_raw16','flow_ssl4','flow_ssl16','ce_fix16')
    for ti,task in enumerate(('ring','xor')):
        if not any(r['task']==task for r in costs):axes[ti].text(.5,.5,'Not yet available',transform=axes[ti].transAxes,ha='center')
        for offset,key,label in ((-.2,'pool_size','Pool rows'),(0.,'visited_unique','Visited rows'),(.2,'accepted_unique','Accepted rows')):
            values=[]
            for name in names:
                group=[r[key] for r in costs if r['task']==task and r['condition']==name]
                values.append(float(np.mean(group)) if group else np.nan)
            axes[ti].bar(np.arange(len(names))+offset,values,width=.2,label=label)
        axes[ti].set(title=task.upper(),ylabel='Mean unique rows / selected candidate',xticks=np.arange(len(names)),
                     xticklabels=['Raw4','Raw16','Conf4','Conf16','CE-Fix16']);axes[ti].legend(fontsize=8)
    fig.savefig(output/'effective-volume.png',dpi=160);fig.savefig(output/'effective-volume.svg');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--skip-checkpoint-audit',action='store_true')
    p.add_argument('--require-complete',action='store_true')
    args=p.parse_args();result=build(args.input,args.output,not args.skip_checkpoint_audit)
    if args.require_complete or (args.input/'complete.json').exists():require_complete(result)
