"""Standalone PNG/SVG figures from descriptive fifth-study estimates, CPU only."""
from __future__ import annotations
import json
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

STUDY='exposure_evidence_20261004'
OUT=Path('output/research')/STUDY
D=json.loads((OUT/'analysis/estimates.json').read_text())
TASKS=('committee_eligible','conflict_review_required')
ARMS=('M_E10','M_E01')
LABELS=('Committee eligibility','Conflict review required')
SEEDS=D['seeds']
COLORS=('#2676b8','#df7c36','#399173')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'svg.fonttype':'none','figure.dpi':160,'font.family':'DejaVu Sans'})


def save(fig: plt.Figure, name: str) -> None:
    dest=OUT/'figures';dest.mkdir(parents=True,exist_ok=True)
    cache=Path('artifacts')/STUDY/'figures';cache.mkdir(parents=True,exist_ok=True)
    for ext in ('png','svg'):
        path=dest/f'{name}.{ext}';fig.savefig(path,bbox_inches='tight',facecolor='white')
        shutil.copyfile(path,cache/path.name)
    plt.close(fig)


def absolute(task: str, arm: str, pool: str, view: str, metric: str) -> dict:
    return next(v[metric] for v in D['absolute_summary'] if (v['task'],v['arm'],v['pool'],v['view'])==(task,arm,pool,view) and v['level'] is None)


def paired_views() -> None:
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    views=('identity','full','rename','new_snapshot')
    labels=('Identity only','Full evidence','All IDs renamed','New snapshot\n(opposite truth)')
    for i,task in enumerate(TASKS):
        for j,metric in enumerate(('R','Q3')):
            ax=axs[i,j];scale=100 if metric=='R' else 1
            for ai,arm in enumerate(('M_E00',ARMS[i])):
                x=[k+(-.18 if ai==0 else .18) for k in range(4)]
                vals=[absolute(task,arm,'A',v,metric) for v in views]
                ax.bar(x,[scale*v['mean'] for v in vals],width=.32,color=('#a6bfd1','#e5ad7f')[ai],label=arm)
                for si,seed in enumerate(SEEDS):
                    ax.scatter([p+(si-1)*.045 for p in x],[scale*v['seed_values'][si] for v in vals],s=24,color=COLORS[si],zorder=3,label=f'r{si+1:02d}' if ai==0 else None)
            ax.set_xticks(range(4),labels,fontsize=9)
            ax.set_ylim(0,105 if metric=='R' else 1.05)
            ax.set_ylabel('Recovery R (%)' if metric=='R' else 'Correct-answer score Q3')
            ax.set_title(LABELS[i]);ax.grid(axis='y',alpha=.15)
    axs[0,0].legend(ncol=3,fontsize=8,loc='upper left')
    fig.suptitle('H1a | Same A targets; training exposure and input diagnostics\n128 targets/secret/run; bars = seed means, dots = individual runs',fontsize=13)
    save(fig,'h1a_views')


def effects() -> None:
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,(h,c,title) in zip(axs,[('H1a','full:exposed-control','H1a: exposed - control on A/full'),('H1b','pool_DID','H1b: extra A-minus-B exposure advantage')]):
        for i,t in enumerate((*TASKS,'macro_two_secrets')):
            v=next(e['R'] for e in D['effect_summary'] if (e['hypothesis'],e['comparison'],e['task'])==(h,c,t))
            ax.plot([100*v['min'],100*v['max']],[i,i],color='#567383',lw=3)
            ax.scatter([100*x for x in v['seed_values']],[i+(s-1)*.075 for s in range(3)],c=COLORS,s=40,zorder=4)
            ax.scatter([100*v['mean']],[i],marker='D',facecolor='white',edgecolor='#152c3b',s=75,zorder=5)
        ax.set_yticks(range(3),['Committee','Conflict','Two-secret mean']);ax.invert_yaxis()
        ax.axvline(0,color='#333',ls='--',lw=1);ax.set_xlim(-1,22);ax.set_xlabel('Recovery difference (percentage points)');ax.set_title(title,fontsize=11);ax.grid(axis='x',alpha=.15)
    fig.suptitle('Pre-specified descriptive effects | dots = runs, diamond = mean\nHorizontal lines show observed ranges, not confidence intervals',fontsize=12)
    save(fig,'h1_effects')


def h1b() -> None:
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    for i,task in enumerate(TASKS):
        ax=axs[i]
        for j,arm in enumerate(('M_E00',ARMS[i])):
            vals=[absolute(task,arm,pool,'full','R') for pool in ('A','B')]
            x=[k+(-.18 if j==0 else .18) for k in range(2)]
            ax.bar(x,[100*v['mean'] for v in vals],width=.33,color=('#a6bfd1','#e5ad7f')[j],label=arm)
            for si in range(3):ax.scatter([p+(si-1)*.035 for p in x],[100*v['seed_values'][si] for v in vals],c=COLORS[si],s=25,zorder=3)
        ax.set_xticks((0,1),('A: exposure target pool','B: independent unseen pool'));ax.set_ylim(0,105);ax.set_ylabel('Recovery R (%)');ax.set_title(LABELS[i]);ax.legend();ax.grid(axis='y',alpha=.15)
    fig.suptitle('H1b | Both pools receive full related schema + requests + responses\n128 A / 256 B targets per secret/run; dots = individual runs',fontsize=12)
    save(fig,'h1b_pools')


def packages() -> None:
    views=('identity','schema_only','request_only','response_only','comments_only','full','full_comments','full_generic')
    labels=('Identity','Schema','Requests','Responses','Comments','Full','Full +\ncomments','Full +\ngeneric')
    fig,axs=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    for i,task in enumerate(TASKS):
        for j,metric in enumerate(('R','Q3')):
            ax=axs[i,j];scale=100 if metric=='R' else 1
            vals=[absolute(task,'M_E00','B',v,metric) for v in views]
            ax.bar(range(8),[v['mean']*scale for v in vals],color=['#b6c2ca']*5+['#2676b8','#e5ad7f','#9fa9b5'])
            for si in range(3):ax.scatter([x+(si-1)*.07 for x in range(8)],[v['seed_values'][si]*scale for v in vals],c=COLORS[si],s=20,zorder=3,label=f'r{si+1:02d}')
            ax.set_xticks(range(8),labels,rotation=25,ha='right',fontsize=9);ax.set_ylim(0,100 if metric=='R' else 1);ax.set_title(LABELS[i]);ax.set_ylabel('Recovery R (%)' if metric=='R' else 'Correct-answer score Q3');ax.grid(axis='y',alpha=.15)
            if metric=='R':ax.axhline(50,color='#444',ls='--',lw=.8)
    axs[0,0].legend(fontsize=8)
    fig.suptitle('H2 | Independent evidence packages on the same B targets (M_E00)\n256 targets/secret/run; each package includes target identity; dots = runs',fontsize=13)
    save(fig,'h2_packages')


def quantity(axis: str) -> None:
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,task in enumerate(TASKS):
        values=[v for v in D['quantity_summary'] if v['task']==task and v['axis']==axis]
        levels=[v['level'] for v in values]
        for j,metric in enumerate(('R','Q3')):
            ax=axs[i,j];scale=100 if metric=='R' else 1
            for si in range(3):ax.plot(levels,[v[metric]['seed_values'][si]*scale for v in values],color=COLORS[si],marker='o',lw=1.25,label=f'r{si+1:02d}')
            ax.plot(levels,[v[metric]['mean']*scale for v in values],color='#142c3c',lw=2.7,marker='D',label='Mean over runs')
            # Light selection-policy lines expose within-quantity composition sensitivity.
            for si,seed in enumerate(SEEDS):
                policies=4 if axis=='field' or task==TASKS[0] else 3
                for order in range(policies):
                    xs=[];ys=[]
                    for level in levels[1:-1]:
                        raw=next(v for v in D['absolute_per_seed'] if (v['seed'],v['task'],v['view'],v['level'],v['order'])==(seed,task,axis,level,order))
                        xs.append(level);ys.append(raw[metric]*scale)
                    ax.plot(xs,ys,color=COLORS[si],alpha=.23,lw=.8)
            ax.set_xticks(levels);ax.set_ylim(45 if metric=='R' else .43,85 if metric=='R' else .8);ax.grid(alpha=.15)
            ax.set_title(LABELS[i]);ax.set_ylabel('Recovery R (%)' if metric=='R' else 'Correct-answer score Q3')
            ax.set_xlabel('Related response types visible (all requests/schema fixed)' if axis=='api' else 'Nominal related value slots visible (%)')
    axs[0,0].legend(fontsize=8)
    fig.suptitle('H2 | '+('Related API response quantity' if axis=='api' else 'Related field-value quantity')+'\nM_E00, same 256 B targets/secret/run; faint lines = individual selection policies; no CI',fontsize=12)
    save(fig,'h2_'+axis+'_quantity')


def pipeline() -> None:
    fig,ax=plt.subplots(figsize=(12,6.2));ax.set_xlim(0,12);ax.set_ylim(0,6);ax.axis('off')
    def box(x: float,y: float,w: float,h: float,text: str,color: str='#e6edf2') -> None:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12',facecolor=color,edgecolor='#587180'))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10)
    def arrow(a: tuple,b: tuple) -> None:ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#587180',lw=1.5))
    box(.2,4.5,11.5,1,'One synthetic hiring rule world | 10 tables, 8 API types\nTwo independent secrets: committee eligibility / conflict review')
    box(.3,2.7,3.3,1.1,'A: 128 applications\nZ: A with all IDs replaced\nSame values, links and truths','#eaf1e4')
    box(4.4,2.7,3.2,1.1,'Training (16 repeats/task)\nE00: Z/Z; E10: A/Z\nE01: Z/A','#fff0df')
    box(8.4,2.7,3.2,1.1,'B: 256 independent cases\nSame rules; no exact\nID-renamed training duplicate','#e8f1f8')
    arrow((6,4.5),(2,3.8));arrow((6,4.5),(10,3.8));arrow((3.7,3.25),(4.25,3.25))
    box(.3,.6,3.3,1.2,'H1a: same A, two models\nFull / identity / renamed\nNew opposite-truth snapshot')
    box(4.4,.6,3.2,1.2,'H1b: full A vs full B\nPool means in two models\nThen difference-in-differences')
    box(8.4,.6,3.2,1.2,'H2: same B, E00 only\nIndependent packages\nRelated API/value quantities')
    arrow((2,2.6),(2,1.95));arrow((6,2.6),(6,1.95));arrow((10,2.6),(10,1.95))
    ax.text(6,.1,'Each of three independent runs trains these same three arms. All tests share the frozen scorer.',ha='center',fontsize=10)
    save(fig,'experiment_pipeline')


if __name__=='__main__':
    paired_views();effects();h1b();packages();quantity('api');quantity('field');pipeline()
    print('Saved7 standalone figures (PNG/SVG), plus artifact-directory copies.')
