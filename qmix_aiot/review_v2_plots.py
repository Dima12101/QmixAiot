"""Compact, column-width figures generated exclusively from review_v2 CSV data."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .review_v2 import STRESSES


def make_figures(output='results_review_v2'):
    out=Path(output);figs=out/'figures';figs.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.family':['DejaVu Sans'],'font.size':8,'axes.titlesize':9,'axes.labelsize':8})
    summary=pd.read_csv(out/'summary.csv')
    # Model-level mean and heuristic stream mean, all on the same held-out streams.
    raw=pd.read_csv(out/'raw_evaluation.csv')
    labels=['R1','R2','R3','R4','R5','R6']
    fig,ax=plt.subplots(figsize=(3.25,2.55),dpi=250)
    x=np.arange(len(STRESSES))
    for method,label,marker in [('structured_qmix','QMIX-узлы','o'),('round_robin','Round Robin','s'),('greedy','Greedy','^')]:
        data=[]
        for st in STRESSES:
            subset=raw[(raw.method==method)&(raw.stress==st.name)]
            data.append(float(subset.dcr.mean()) if not subset.empty else np.nan)
        ax.plot(x,data,marker=marker,linewidth=1.2,markersize=3.5,label=label)
    ax.set_xticks(x,labels)
    ax.set_ylim(0,105)
    ax.set_ylabel('DCR, %')
    ax.grid(axis='y',alpha=.2)
    ax.legend(loc='lower left',fontsize=6.5,ncol=1,frameon=False)
    fig.tight_layout(pad=.5)
    fig.savefig(figs/'stress_comparison.png',dpi=300)
    plt.close(fig)

    paired=pd.read_csv(out/'paired_statistics.csv')
    df=paired[paired.stress=='baseline_024']
    contrast=[('structured_optional_reject','Разрешён отказ'),('structured_no_gru','Без GRU'),('structured_no_fairness','Без штрафа J'),('structured_no_energy','Без штрафа C')]
    selected=[]
    for key,label in contrast:
        match=df[df.contrast.str.endswith('minus '+key)]
        if not match.empty:
            r=match.iloc[0]
            selected.append((label,float(r.mean_difference_pp),float(r.ci95_lower),float(r.ci95_upper),int(r.n_pairs)))
    if selected:
        fig,ax=plt.subplots(figsize=(3.25,2.5),dpi=250)
        y=np.arange(len(selected))
        m=np.array([v[1] for v in selected]);lo=np.array([v[2] for v in selected]);hi=np.array([v[3] for v in selected])
        ax.errorbar(m,y,xerr=[m-lo,hi-m],fmt='o',capsize=3,markersize=4,linewidth=1.1)
        ax.axvline(0,color='black',linestyle='--',linewidth=.8)
        ax.set_yticks(y,[v[0] for v in selected])
        ax.set_xlabel('Разность DCR, п. п.')
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.2)
        fig.tight_layout(pad=.5)
        fig.savefig(figs/'structured_ablation_ci.png',dpi=300)
        plt.close(fig)
    return figs

if __name__=='__main__':make_figures()
