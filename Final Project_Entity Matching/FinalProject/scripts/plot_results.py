#!/usr/bin/env python3
"""Generate report-ready plots and median/min/max summaries from real measurements."""
import csv
import statistics as st
import sys
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path(sys.argv[1] if len(sys.argv) > 1 else 'results')
charts = out / 'charts'
charts.mkdir(parents=True, exist_ok=True)
def rows(name):
    with (out / name).open(newline='') as f:
        return list(csv.DictReader(f))
bench, accuracy, blocking = (rows(n) for n in ('benchmark.csv','accuracy.csv','blocking.csv'))
keys = ['label','implementation','device','seed','records','pairs','blocking','corruption','overlap','threshold','weight_name','weight_address','weight_zip','weight_dob','threads','batch','streams','pinned','layout','shared']
measures = ['setup_ms','h2d_ms','kernel_ms','d2h_ms','pipeline_ms','rank_ms','total_ms','workflow_ms','cpu_speedup','comparisons_per_second']
groups = defaultdict(list)
for r in bench:
    groups[tuple(r[k] for k in keys)].append(r)
summary=[]
for key, rr in groups.items():
    s=dict(zip(keys,key)); s['n']=len(rr)
    for m in measures:
        vals=[float(r[m]) for r in rr]
        for name, value in [('median',st.median(vals)),('min',min(vals)),('max',max(vals))]:
            s[f'{m}_{name}']=value
    s['max_score_mismatches']=max(int(r['score_mismatches']) for r in rr)
    s['all_rankings_equal']=int(all(r['ranking_equal']=='1' for r in rr))
    summary.append(s)
with (out/'summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)

plt.rcParams.update({'figure.dpi':130,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,ax,name,title,x,y):
    ax.set(title=title,xlabel=x,ylabel=y);ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(charts/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
impls=['cpu','baseline','optimized']; labels={'cpu':'Sequential CPU','baseline':'Baseline CUDA','optimized':'Optimized CUDA'}
def select(label,impl): return [r for r in summary if r['label']==label and r['implementation']==impl]
for metric,title,y,name in [('total_ms','Matching runtime vs. candidate pairs','Median runtime (ms)','01_scalability'),('cpu_speedup','CUDA speedup vs. sequential CPU','Median paired speedup (x)','02_speedup'),('comparisons_per_second','Matching throughput','Comparisons per second','03_throughput')]:
    fig,ax=plt.subplots(figsize=(7.4,4.5)); any_data=False
    for impl in impls:
        if metric=='cpu_speedup' and impl=='cpu':continue
        rr=sorted(select('scale',impl),key=lambda r:int(r['pairs']))
        if not rr:continue
        any_data=True;x=[int(r['pairs']) for r in rr];v=[r[metric+'_median'] for r in rr]
        err=[[max(0,a-r[metric+'_min']) for a,r in zip(v,rr)],[max(0,r[metric+'_max']-a) for a,r in zip(v,rr)]]
        ax.errorbar(x,v,yerr=err,marker='o',capsize=3,label=labels[impl])
    if not any_data:plt.close(fig);continue
    ax.set_xscale('log');ax.legend()
    if metric in ('total_ms','comparisons_per_second'):ax.set_yscale('log')
    if metric=='cpu_speedup':ax.axhline(1,color='gray',ls='--',lw=1)
    save(fig,ax,name,title,'Candidate pairs (log scale)',y)
fig,ax=plt.subplots(figsize=(7.4,4.5));any_data=False
for impl in ('baseline','optimized'):
    rr=sorted(select('block_size',impl),key=lambda r:int(r['threads']))
    if rr:
        any_data=True;ax.plot([int(r['threads']) for r in rr],[r['kernel_ms_median'] for r in rr],marker='o',label=labels[impl])
if any_data:
    ax.set_xticks([64,128,256,512]);ax.legend();save(fig,ax,'04_block_size','CUDA launch configuration','Threads per block','Median summed kernel time (ms)')
else:plt.close(fig)
order=['ablation_aos_pageable','ablation_soa_pageable','ablation_soa_pinned','ablation_two_streams','ablation_four_streams','ablation_shared']
short=['AoS / pageable','SoA / pageable','SoA / pinned','2 streams','4 streams','2 streams + shared']
rr=[(name,r) for label,name in zip(order,short) for r in select(label,'optimized')]
if rr:
    fig,ax=plt.subplots(figsize=(8.2,4.8));ax.barh([x for x,r in rr],[r['total_ms_median'] for x,r in rr]);ax.invert_yaxis();save(fig,ax,'05_optimization','Optimized CUDA ablation','Median total runtime (ms)','Configuration')
    fig,ax=plt.subplots(figsize=(8.2,4.8));x=list(range(len(rr)));width=.22
    for i,(m,lab) in enumerate([('h2d_ms','H2D'),('kernel_ms','Kernel'),('d2h_ms','D2H')]):ax.bar([j+(i-1)*width for j in x],[r[m+'_median'] for _,r in rr],width,label=lab)
    ax.set_xticks(x,[name for name,_ in rr],rotation=25,ha='right');ax.legend();save(fig,ax,'06_phase_timings','Summed phase timings (may overlap)','Configuration','Median summed event time (ms)')
# Accuracy is deterministic for fixed data; use one CPU reference row per configuration.
a=[r for r in accuracy if r['label']=='accuracy' and r['implementation']=='cpu' and r['repeat']=='1']
if a:
    corruptions=sorted({float(r['corruption']) for r in a})
    for m in ('precision','recall','f1'):
        fig,ax=plt.subplots(figsize=(7.4,4.5))
        for c in corruptions:
            rr=sorted([r for r in a if float(r['corruption'])==c],key=lambda r:float(r['threshold']))
            ax.plot([float(r['threshold']) for r in rr],[float(r[m]) for r in rr],marker='o',label=f'Corruption {c:.0%}')
        ax.set_ylim(0,1.04);ax.legend();save(fig,ax,'07_'+m,m.capitalize()+' vs. matching threshold','Threshold',m.capitalize())
b=[r for r in blocking if r['label']=='blocking']
if b:
    fig,ax=plt.subplots(figsize=(7.4,4.5));ax.bar([r['blocking'] for r in b],[int(r['candidate_pairs']) for r in b]);ax.set_yscale('log');save(fig,ax,'08_candidate_reduction','Candidate reduction from blocking','Blocking strategy','Candidate pairs (log scale)')
    fig,ax=plt.subplots(figsize=(7.4,4.5));x=list(range(len(b)));ax.bar([i-.17 for i in x],[float(r['blocking_recall']) for r in b],.34,label='Blocking recall')
    final={r['blocking']:float(r['recall']) for r in accuracy if r['label']=='blocking' and r['implementation']=='cpu' and r['repeat']=='1'}
    ax.bar([i+.17 for i in x],[final.get(r['blocking'],float('nan')) for r in b],.34,label='Final recall');ax.set_xticks(x,[r['blocking'] for r in b]);ax.set_ylim(0,1.05);ax.legend();save(fig,ax,'09_blocking_recall','Blocking and final matching recall','Blocking strategy','Recall')
print('Wrote summary.csv and charts to',out)
