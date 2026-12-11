"""Generate report plots at their actual 6.5-inch printed width, using 12-point type."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from automl.common import read_json

OUT=Path('reports/figures');OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':12,'axes.titlesize':12,'axes.labelsize':12,
                     'xtick.labelsize':12,'ytick.labelsize':12,'legend.fontsize':12,
                     'figure.dpi':200,'savefig.bbox':None,'axes.spines.top':False,
                     'axes.spines.right':False})


def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=220)
    plt.close(fig)


def main(search_only=False):
    ga=read_json('runs/main/ga_seed1/result.json')
    bo=read_json('runs/main/bo_seed1/result.json')
    fig,ax=plt.subplots(figsize=(6.5,2.8),layout='constrained')
    gs=ga['generations']
    ax.plot([g['generation'] for g in gs],[g['mean'] for g in gs],'o-',label='Population mean')
    ax.plot([g['generation'] for g in gs],[g['maximum'] for g in gs],'s-',label='Population maximum')
    ax.set(xlabel='Generation',ylabel='Validation macro-F1',xticks=[g['generation'] for g in gs])
    ax.legend(loc='best');save(fig,'ga_population')

    fig,ax=plt.subplots(figsize=(6.5,3.1),layout='constrained')
    births={i['id']:next(t['generation'] for t in ga['trials'] if t['evaluation']-1==i['id'])
            for i in ga['individuals']}
    for i in ga['individuals']:
        for p in i['parents']:
            ax.plot([births[p],births[i['id']]],[p,i['id']],color='.82',lw=.5,zorder=0)
    points=[(g['generation'],i) for g in gs for i in g['population']]
    im=ax.scatter([g for g,i in points],[i['id'] for g,i in points],
                  c=[i['fitness'] for g,i in points],s=[15+12*i['age'] for g,i in points])
    ages=sorted({i['age'] for g,i in points})
    handles=[ax.scatter([],[],s=15+12*age,color='.45',label=f'Age {age}') for age in ages]
    ax.legend(handles=handles,loc='upper left',frameon=False)
    fig.colorbar(im,ax=ax,label='Validation macro-F1')
    ax.set(xlabel='Generation',ylabel='Individual birth ID',xticks=[g['generation'] for g in gs])
    save(fig,'ga_genealogy')

    fig,axes=plt.subplots(2,1,figsize=(6.5,3.8),layout='constrained',gridspec_kw={'height_ratios':[1,1]})
    scores=np.array([t['fitness'] for t in bo['trials']]); incumbent=-1
    for t in bo['trials']:
        a=['relu','sigmoid','tanh'].index(t['candidate']['activation'])
        im=axes[0].scatter(t['candidate']['batch_size'],a,c=[t['fitness']],vmin=min(scores),vmax=max(scores),s=55)
        if t['fitness']>incumbent:
            axes[0].annotate(str(t['evaluation']),(t['candidate']['batch_size'],a),
                             xytext=(0,8),textcoords='offset points',ha='center',fontsize=12)
            incumbent=t['fitness']
    axes[0].set(xlabel='Integer batch size',yticks=[0,1,2],yticklabels=['ReLU','sigmoid','tanh'],
                xlim=(0,1050),ylim=(-.5,2.8))
    fig.colorbar(im,ax=axes[0],label='Validation F1')
    axes[1].plot(range(1,31),scores,'o-',ms=3,label='Observed')
    axes[1].plot(range(1,31),np.maximum.accumulate(scores),label='Incumbent')
    axes[1].set(xlabel='Evaluation number',ylabel='Validation F1')
    axes[1].legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1),frameon=False,borderaxespad=0)
    save(fig,'bo_atlas')

    grid=read_json('runs/audit/grid.json')['records']
    z=np.array([r['validation_f1'] for r in grid]).reshape(7,3).T
    fig,ax=plt.subplots(figsize=(6.5,2.5),layout='constrained')
    im=ax.imshow(z,aspect='auto',vmin=min(z.flat),vmax=max(z.flat),cmap='YlGnBu')
    for i in range(3):
        for j in range(7):
            ax.text(j,i,f'{z[i,j]:.3f}',ha='center',va='center',fontsize=12,
                    color='white' if z[i,j]>.965 else 'black')
    ax.set(xticks=range(7),xticklabels=[16,32,64,128,256,512,1024],
           yticks=range(3),yticklabels=['ReLU','sigmoid','tanh'],xlabel='Batch size (measured grid)')
    save(fig,'grid')

    if search_only:
        return

    fig,ax=plt.subplots(figsize=(6.5,2.7),layout='constrained')
    for method,color in [('ga','#2d6a9f'),('bo','#b35b20'),('random','#478251')]:
        runs=[read_json(f'runs/main/{method}_seed{s}/result.json') for s in [1,2,3]]
        curves=np.array([np.maximum.accumulate([t['fitness'] for t in r['trials']]) for r in runs])
        ax.plot(range(1,31),curves.mean(axis=0),label=method.upper(),color=color)
        ax.fill_between(range(1,31),curves.min(axis=0),curves.max(axis=0),color=color,alpha=.13)
        if method=='ga':
            ax.scatter([30]*3,[r['winner_fitness'] for r in runs],marker='x',s=45,color=color,zorder=5)
    ax.set(xlabel='Unique objective evaluations',ylabel='Validation macro-F1')
    ax.legend(ncol=3);save(fig,'repeated_search')

    fig,ax=plt.subplots(figsize=(6.5,3),layout='constrained')
    for method in ['ga','bo']:
        r=read_json(f'runs/final/{method}_final.json')
        ax.plot([h['epoch'] for h in r['history']],[h['train_f1'] for h in r['history']],label=method.upper())
    ax.set(xlabel='Full combined-data epoch',ylabel='Training macro-F1')
    ax.legend();save(fig,'final_training')

    from automl.common import save_json
    save_json(OUT/'typography.json',{'printed_width_inches':6.5,'all_plot_font_sizes_points':12,
                                   'raster_dpi':220,'tight_bbox_scaling':False})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--search-only',action='store_true')
    main(parser.parse_args().search_only)
