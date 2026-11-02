"""Vector scientific figures from audited predictions; no invented observations."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import NullFormatter, MaxNLocator

OUTPUT = Path(sys.argv[1]).resolve(); FIGURES = OUTPUT/'figures'; FIGURES.mkdir(exist_ok=True)
read = lambda path: json.loads(Path(path).read_text(encoding='utf-8'))
CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
cfg = read(CHAT/'outputs/P2_年度条件生成_20261031_114535/config.json')
algebra = read(OUTPUT/'误差分解与树高替换.json')
sampling = read(OUTPUT/'采样与重载检查.json')
probes = read(OUTPUT/'固定权重输入敏感度.json')
height = read(OUTPUT/'树高40年同跨度检查.json')
SCALE = np.array([10.90645,3.39567])
AGES = np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500])
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8,
    'axes.titlesize': 8.5, 'axes.titleweight': 'normal', 'axes.linewidth': .6,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'xtick.major.width': .6, 'ytick.major.width': .6,
    'lines.linewidth': 1.1, 'legend.fontsize': 7, 'legend.frameon': False,
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white'})
BLUE = '#527D99'; ORANGE = '#B78060'; GREEN = '#748E7C'; GRAY = '#666A70'; BLACK = '#292D32'


def clean(axis, letter, title):
    axis.spines[['top','right']].set_visible(False)
    axis.tick_params(direction='out', length=3)
    axis.grid(False)
    axis.set_title(title, loc='left', pad=8)
    axis.text(-.15,1.065,letter,transform=axis.transAxes,weight='bold',fontsize=9,va='top')
    axis.xaxis.set_major_locator(MaxNLocator(4))


def export(fig, name):
    fig.canvas.draw()
    fig.set_layout_engine(None)
    for extension in ('svg', 'pdf', 'png'):
        fig.savefig(FIGURES/(name+'_english.'+extension), dpi=300)
    for obj in fig.findobj(match=Text): obj.set_visible(False)
    for axis in fig.axes:
        axis.xaxis.set_major_formatter(NullFormatter()); axis.yaxis.set_major_formatter(NullFormatter())
    for extension in ('svg', 'pdf', 'png'):
        fig.savefig(FIGURES/(name+'_unlabelled.'+extension), dpi=300)
    plt.close(fig)
    if '<text' in (FIGURES/(name+'_unlabelled.svg')).read_text(encoding='utf-8'):
        raise ValueError('Unlabelled SVG still contains text')


def endpoint_reference(initial, start, lead):
    ages = AGES+start
    query = np.clip(ages+lead, ages[0], ages[-1])
    hi = np.searchsorted(ages, query, side='right').clip(1,14); lo = hi-1
    w = (np.log(query)-np.log(ages[lo]))/(np.log(ages[hi])-np.log(ages[lo]))
    return initial[:,lo]+(initial[:,hi]-initial[:,lo])*w[None,:,None]


def main():
    data = np.load(Path(cfg['cache'])/'holdout_y.npy', mmap_mode='r')
    model_root = Path(cfg['output'])/'models/early20_seed20261031'
    fig, axs = plt.subplots(2,2,figsize=(7.2,5.8),layout='constrained')
    axis = axs[0,0]; ranges=[]
    rng = np.random.default_rng(20261031)
    selected = rng.choice(15000,4000,replace=False)
    for start,label,color in [(0,'Earlier period',BLUE),(20,'Later period',ORANGE)]:
        initial = np.array(data[:,:,start,:2],dtype='float64')
        reference = endpoint_reference(initial,start,20).reshape(-1,2)/SCALE
        target = np.array(data[:,:,start+20,:2],dtype='float64').reshape(-1,2)/SCALE
        name = 'diffusion_'+('late_' if start else '')+'historical_check_endpoint.npy'
        prediction = np.load(model_root/name,mmap_mode='r')
        required = (target-reference)[:,1]; actual = (prediction-reference)[:,1]
        ranges.extend([required[selected].min(),required[selected].max(),actual[selected].min(),actual[selected].max()])
        axis.scatter(required[selected],actual[selected],s=2.2,alpha=.25,c=color,marker='o' if start==0 else '^',edgecolors='none',label=label,rasterized=False)
    lower,upper=min(ranges),max(ranges); margin=(upper-lower)*.04
    axis.plot([lower-margin,upper+margin],[lower-margin,upper+margin],ls='--',c=BLACK,lw=.75)
    axis.set(xlim=(lower-margin,upper+margin),ylim=(lower-margin,upper+margin),
             xlabel='Required AGB correction',ylabel='Learned AGB correction')
    clean(axis,'a','Correction transfer across periods')
    axis.legend(loc='upper left',markerscale=2)
    axis=axs[0,1]
    initial=np.array(data[:,:,20,:2],dtype='float64'); truth=np.array(data[:,:,21:41,:2],dtype='float64')/SCALE
    refs=np.stack([endpoint_reference(initial,20,lead) for lead in range(1,21)],2)/SCALE
    reference_mse=((refs-truth)**2).mean((0,1))[:,1]
    old=np.load(Path(cfg['reference_gru'])/'profile_late_historical_check_trajectory.npy',mmap_mode='r')
    old=np.maximum(np.asarray(old,dtype='float64'),0.).reshape(1000,15,20,2)
    old_mse=((old-truth)**2).mean((0,1))[:,1]
    new=np.array(sampling['late_historical_check']['official_diffusion4x8']['annual_mse'])[:,1]
    for values,label,color,style in [(old_mse,'Old GRU',GRAY,'--'),(reference_mse,'Age reference',GREEN,':'),(new,'P2 generation',BLUE,'-')]:
        axis.plot(np.arange(1,21),values,color=color,ls=style,label=label)
    axis.set(xlabel='Forecast lead (years)',ylabel='AGB MSE',xlim=(1,20),ylim=(0,max(new.max(),reference_mse.max(),old_mse.max())*1.08))
    clean(axis,'b','Later-period error by forecast lead');axis.legend(loc='upper left')
    axis=axs[1,0]
    variants=['original','early_CO2_only','early_aux_initial_only','both']
    labels=['Actual','Earlier CO2','Earlier other states','Both earlier']
    for kind,offset,color,marker,label in [('direct',-.10,GRAY,'s','Direct'),('diffusion',.10,BLUE,'o','Generation')]:
        vals=[probes['holdout'][kind][v]['agb_mse'] for v in variants]
        axis.scatter(vals,np.arange(4)+offset,c=color,s=23,marker=marker,label=label,zorder=3)
    axis.axvline(algebra['holdout']['late_historical_check']['scores']['old_GRU']['agb_mse'],color=BLACK,lw=.8,ls='--',label='Old GRU')
    axis.set(yticks=np.arange(4),yticklabels=labels,xlabel='AGB MSE',xlim=(0,.205),ylim=(3.45,-.6))
    clean(axis,'c','Counterfactual input sensitivity');axis.legend(loc='lower right')
    axis=axs[1,1]
    variants=['official_diffusion4x8','diffusion16x8','diffusion4x32','diffusion4x8_seed2','diffusion4x1']
    labels=['4 draws / 8 steps','16 draws / 8 steps','4 draws / 32 steps','Different noise seed','4 draws / 1 step']
    vals=[sampling['late_historical_check'][v]['agb_mse'] for v in variants]
    axis.scatter(vals,np.arange(5),s=23,c=BLUE,zorder=3)
    axis.axvline(algebra['holdout']['late_historical_check']['scores']['old_GRU']['agb_mse'],color=BLACK,lw=.8,ls='--',label='Old GRU')
    axis.set(yticks=np.arange(5),yticklabels=labels,xlabel='AGB MSE',xlim=(0,.18),ylim=(4.5,-.6))
    clean(axis,'d','Fixed-weight sampling checks');axis.legend(loc='lower left')
    export(fig,'Fig1_AGB_diagnosis')

    fig,axs=plt.subplots(1,2,figsize=(7.2,2.8),layout='constrained')
    axis=axs[0]
    methods=['old_GRU','reference_only','diffusion'];labels=['Old GRU','Age reference','P2 generation']
    for period,offset,color,marker,label in [('historical_check',-.10,GRAY,'s','Earlier period'),('late_historical_check',.10,BLUE,'o','Later period')]:
        vals=[algebra['holdout'][period]['scores'][name]['height_mse'] for name in methods]
        axis.scatter(vals,np.arange(3)+offset,color=color,s=24,marker=marker,label=label)
    axis.set(yticks=np.arange(3),yticklabels=labels,xlabel='Height MSE',xlim=(0,.08),ylim=(2.45,-.7))
    clean(axis,'a','Twenty-year task: period dependence');axis.legend(loc='upper right')
    axis=axs[1]
    methods=['best0085','P2_frozen20weight_height40','initial_age_reference_height40'];labels=['Frozen 0.085','P2: 20-year weights','Age reference']
    for split,offset,color,marker,label in [('val',-.10,GREEN,'s','338 validation sites'),('holdout',.10,BLUE,'o','1,000 check sites')]:
        vals=[height[split]['scores'][method]['height_mse'] for method in methods]
        axis.scatter(vals,np.arange(3)+offset,color=color,s=24,marker=marker,label=label)
    axis.set(yticks=np.arange(3),yticklabels=labels,xlabel='Height MSE',xlim=(0,.12),ylim=(2.45,-.7))
    clean(axis,'b','Forty-year inference: height replacement');axis.legend(loc='upper right')
    export(fig,'Fig2_height_reuse')
    captions={
        'Fig1_AGB_diagnosis': 'AGB failure diagnosis on previously inspected historical sites. (a) Required versus learned endpoint reference corrections, in competition-scaled units, for the same 4,000 randomly selected trajectories from the 1,000-site check set in each period. Corrections are effective values after the final nonnegative floor. (b) Later-period AGB MSE over forecast lead. (c) Fixed-weight counterfactual replacement of CO2 channels and/or five auxiliary initial states with earlier-period values. These artificial input combinations diagnose model sensitivity and are not valid future-input corrections. (d) Fixed-weight sampling alternatives. All points and curves are descriptive results; the check set is not a new blind test.',
        'Fig2_height_reuse': 'Evidence for and against reusing the P2 height output. (a) Earlier and later twenty-year tasks on the same 1,000-site check set. The pure age reference outperforms P2 generation only in the later period. (b) Forty-year inference using the frozen twenty-year P2 weights, compared with the frozen 0.085 ensemble and the age reference. This is an inference-horizon extension, not a newly trained forty-year P2 model. AGB outputs remain exactly those of the 0.085 ensemble in the corresponding combined-score comparisons. Historical validation and check sets have been inspected previously.'}
    (FIGURES/'figure_captions.md').write_text('\n\n'.join('**'+name+'**\n\n'+caption for name,caption in captions.items()),encoding='utf-8')
    shutil.copy2(Path(__file__).resolve(),OUTPUT/'source'/Path(__file__).name)
    print(json.dumps({'figures':str(FIGURES),'english_svg_text_editable':True,'unlabelled_svg_no_text_verified':True},ensure_ascii=True))


if __name__=='__main__':main()
