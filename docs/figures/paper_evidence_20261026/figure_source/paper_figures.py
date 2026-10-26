"""CarbonGlobe scientific figure set: frozen-model evidence, attribution and context.

Figures are drawn at their intended 180 mm publication width; no model fitting here.
"""
from __future__ import annotations
import argparse,csv,hashlib,html,json,os,shutil,zipfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np

ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--project',type=Path,required=True);ap.add_argument('--sources',type=Path,required=True)
args=ap.parse_args();out=args.output.resolve();root=args.project.resolve();sources=args.sources.resolve();analysis=out/'analysis'
os.environ.setdefault('MPLCONFIGDIR',str(out.parent.parent/'work/mpl-config'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,ticker,colors,cm
from matplotlib.patches import Rectangle,FancyArrowPatch,Polygon
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection,QuadMesh
for name in ['arial.ttf','arialbd.ttf']:
    p=Path('C:/Windows/Fonts')/name
    if p.exists():font_manager.fontManager.addfont(str(p))
plt.rcParams.update({'font.family':'Arial','font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,
    'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.linewidth':.6,
    'xtick.direction':'out','ytick.direction':'out','xtick.major.width':.6,'ytick.major.width':.6,
    'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.spines.top':False,'axes.spines.right':False,
    'lines.linewidth':1.15,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    'mathtext.fontset':'stixsans','axes.unicode_minus':False,'figure.facecolor':'white','savefig.facecolor':'white'})
A=np.load(analysis/'analysis_arrays.npz',allow_pickle=False)
S=np.load(analysis/'spatial_arrays.npz',allow_pickle=False)
O=np.load(analysis/'sensitivity_arrays.npz',allow_pickle=False)
G=np.load(analysis/'grouped_shapley_arrays.npz',allow_pickle=False) if (analysis/'grouped_shapley_arrays.npz').exists() else None
R=json.loads((analysis/'analysis_results.json').read_text(encoding='utf-8'))
SP=json.loads((analysis/'spatial_provenance.json').read_text(encoding='utf-8'))
FD=json.loads((analysis/'feature_dictionary.json').read_text(encoding='utf-8'))
GROUPS=FD['summary_groups'];SCALE=np.array([10.90645,3.39567]);AGES=np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500])
NAMES=['S1','S2','S3','S4','S5','Stack'];C={'S1':'#6C7A89','S2':'#D55E00','S3':'#0072B2','S4':'#009E73','S5':'#AA4499','Stack':'#CCAA33'}
TARGETS=['Height','Aboveground biomass'];UNITS=['m',r'kg C m$^{-2}$'];PFT=['ENF','DNF','DBF','EBF'];PFT_COL=['#2A7F62','#6DAF91','#C58F3C','#2B607C']
figures=[];layout_records=[]
for folder in ['pdf','svg','png','preview','tables','figure_source']:(out/folder).mkdir(exist_ok=True)

def fig(height):return plt.figure(figsize=(180/25.4,height/25.4),dpi=150)
def panel(ax,text):ax.set_title(text,loc='left',pad=6,fontweight='bold')
def grid(ax,axis='y'):ax.grid(axis=axis,color='#DDE3E6',lw=.5,zorder=0);ax.set_axisbelow(True)
def footer(f,text):f.text(.025,.015,text,fontsize=8,va='bottom',color='#40515E')
def label_name(name):return 'Stack' if name=='Stack' else name
def model_legend(f,names=NAMES,anchor=(.5,.99)):
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],color=C[n],lw=2,label=n) for n in names]
    f.legend(handles=handles,ncol=len(names),loc='upper center',bbox_to_anchor=anchor,frameon=False,columnspacing=1.4,handlelength=1.7)
def short_label(s):
    return s.replace('Hourly air temperature','Hourly air T').replace('Air temperature','Air T').replace('Specific humidity','Humidity').replace('Soil temperature','Soil T').replace('Solar radiation','Solar rad.').replace('Hydraulic conductivity','Hydraulic cond.').replace('Saturated water content','Sat. water').replace('Residual water content','Residual water').replace('seasonality','seasonal SD').replace('0.0988 m','0.10 m').replace('0.1952 m','0.20 m').replace('0.3859 m','0.39 m').replace('0.7626 m','0.76 m').replace('1.5071 m','1.51 m')

def save(f,slug,title,zh,en,cohort):
    # Physical-size and crop checks; visual review of PDF pages follows export.
    for text in f.findobj(matplotlib.text.Text):
        if text.get_text():text.set_text(text.get_text().replace('CO2',r'CO$_2$'))
    # Keep heatmap/colorbar cells as vector shapes in the PDF and editable SVG.
    for axis in f.axes:
        for collection in axis.collections:
            collection.set_rasterized(False)
            if isinstance(collection,QuadMesh) and getattr(axis,'_colorbar',None) is not None:
                collection.set_edgecolor('face')
    f.canvas.draw();renderer=f.canvas.get_renderer();outside=[];undrawn_ticks=set()
    # Matplotlib creates tick-label artists beyond the visible limits but does not draw them.
    for ax in f.axes:
        for values,labels,limits in [(ax.get_xticks(),ax.get_xticklabels(),ax.get_xlim()),(ax.get_yticks(),ax.get_yticklabels(),ax.get_ylim())]:
            low,high=sorted(limits)
            undrawn_ticks.update(id(t) for value,t in zip(values,labels) if not ax.axison or value<low-1e-9 or value>high+1e-9)
    for t in f.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text() or id(t) in undrawn_ticks:continue
        b=t.get_window_extent(renderer)
        if b.width<1 or b.height<1:continue
        # Text may touch the axes margin, but may not be cropped by the figure.
        if b.x0<-.7 or b.y0<-.7 or b.x1>f.bbox.width+.7 or b.y1>f.bbox.height+.7:outside.append(t.get_text())
    if outside:raise ValueError(slug+' cropped text: '+repr(outside))
    for ext in ['pdf','svg']:f.savefig(out/ext/(slug+'.'+ext))
    f.savefig(out/'png'/(slug+'.png'),dpi=600);f.savefig(out/'preview'/(slug+'.png'),dpi=220)
    atlas.savefig(f);plt.close(f)
    figures.append(dict(slug=slug,title=title,caption_zh=zh,caption_en=en,cohort=cohort))
    layout_records.append(dict(slug=slug,width_mm=180,height_mm=round(f.get_figheight()*25.4,3),font_min_pt=8,png_dpi=600,crop_check='passed'))
    print('Rendered '+slug,flush=True)

def performance():
    f=fig(126);axes=f.subplots(2,2);f.subplots_adjust(left=.10,right=.98,bottom=.15,top=.94,wspace=.32,hspace=.61)
    x=np.arange(6)
    for j,ax in enumerate(axes[0]):
        y=np.array([R['metrics']['holdout'][n]['rmse_raw'][j] for n in NAMES]);ci=np.array([R['bootstrap'][n]['rmse_raw'] for n in NAMES])[:,:,j]
        ax.bar(x,y,color=[C[n] for n in NAMES],width=.66,zorder=2)
        ax.errorbar(x,y,yerr=np.stack([y-ci[:,0],ci[:,1]-y]),fmt='none',ecolor='#273B49',capsize=2,lw=.8,zorder=3)
        ax.set_xticks(x,NAMES);ax.set_ylabel('RMSE ('+UNITS[j]+')');grid(ax)
        panel(ax,f'({chr(97+j)}) '+TARGETS[j])
    ax=axes[1,0];y=np.array([R['metrics']['holdout'][n]['mse'] for n in NAMES]);ci=np.array([R['bootstrap'][n]['mse'] for n in NAMES])
    ax.bar(x,y,color=[C[n] for n in NAMES],width=.66,zorder=2);ax.errorbar(x,y,yerr=np.stack([y-ci[:,0],ci[:,1]-y]),fmt='none',ecolor='#273B49',capsize=2,lw=.8,zorder=3)
    ax.set_xticks(x,NAMES);ax.set_ylabel('Competition-scale MSE');grid(ax);panel(ax,'(c) Historical evaluation MSE')
    ax=axes[1,1];names=['V1.0.1','S1','S2','S3','S4','S5'];values=[float(R['public_scores'][n]) for n in names]
    ax.bar(x,values,color=['#A8B0B6']+[C[n] for n in names[1:]],width=.66,zorder=2)
    ax.set_xticks(x,names,rotation=25,ha='right');ax.set_ylim(0,.325);ax.set_ylabel('Public leaderboard MSE');grid(ax);panel(ax,'(d) Public leaderboard MSE')
    for i,v in enumerate(values):ax.text(i,v+.008,f'{v:.3f}',ha='center',fontsize=8)
    footer(f,'Historical check: 1,000 sites × 15 ages. Error bars: 95% site-bootstrap intervals. Stack has no public score.')
    save(f,'Fig01_model_performance','模型性能与公开榜对比',
        '前三个面板在相同1,000个历史检查站点、15个初始林龄上比较模型；误差线为按站点重抽样2,000次的95%区间。Stack使用第二层按站点五折交叉拟合的预测。公开榜单独展示，只保留截图中的三位小数，不为其编造误差线。区间以既定预测为条件，不代表重复训练的不确定性。',
        'Historical and public-leaderboard performance. Panels (a-c) use the same 1,000 historical-check sites with 15 initial ages per site. Whiskers are percentile intervals from 2,000 site-cluster bootstrap samples, conditional on the fitted predictions. Stack uses cross-fitted meta-regression predictions. Panel (d) reports screenshot-displayed public scores to three decimal places; Stack has not been submitted.', 'historical check / future public scores')

def parity():
    names=['S1','S3','S4','Stack'];f=fig(117);axes=f.subplots(2,4);f.subplots_adjust(left=.09,right=.90,top=.91,bottom=.16,wspace=.26,hspace=.43)
    for j in range(2):
        true=A['holdout_truth'][:,j]*SCALE[j];maxval=max(true.max(),*[A['holdout_'+n][:,j].max()*SCALE[j] for n in names])*1.025
        for col,n in enumerate(names):
            ax=axes[j,col];p=A['holdout_'+n][:,j]*SCALE[j]
            hb=ax.hexbin(true,p,gridsize=38,extent=(0,maxval,0,maxval),mincnt=1,cmap='cividis',norm=colors.LogNorm(vmin=1,vmax=1500),linewidths=0)
            ax.plot([0,maxval],[0,maxval],ls='--',color='#9A422D',lw=.8)
            ax.set(xlim=(0,maxval),ylim=(0,maxval));ax.set_aspect('equal')
            ax.xaxis.set_major_locator(ticker.MaxNLocator(3));ax.yaxis.set_major_locator(ticker.MaxNLocator(3))
            if j==0:panel(ax,n)
            if col==0:ax.set_ylabel('Predicted '+('height (m)' if j==0 else 'AGB ('+UNITS[j]+')'))
            else:ax.tick_params(labelleft=False)
            ax.set_xlabel('ED reference ('+UNITS[j]+')')
            met=R['metrics']['holdout'][n];ax.text(.045,.955,f'$R^2$ = {met["r2"][j]:.3f}\nRMSE = {met["rmse_raw"][j]:.2f}',transform=ax.transAxes,va='top',fontsize=8,bbox=dict(fc='white',ec='none',alpha=.85,pad=1))
        cbax=f.add_axes([.925,.57 if j==0 else .21,.012,.29]);cb=f.colorbar(hb,cax=cbax);cb.set_label('Samples per hexagon',fontsize=8);cb.ax.tick_params(labelsize=8)
    footer(f,'15,000 site-age endpoints per model. ED values are simulator references, not field observations.')
    save(f,'Fig02_reference_prediction_density','参考模拟值与预测值密度图',
        '每个模型使用相同15,000条历史检查记录。六边形颜色表示样本密度，对角虚线表示预测等于ED参考值。两项目标分行显示，各行统一坐标与色标。R²汇总了15个林龄，不等于独立站点或未来情景的预测能力。',
        'Endpoint reference-prediction hexbin plots on the historical-check set. Color represents the number of site-age records per hexagon, with identical count normalization across panels. Dashed lines denote equality. Reference values are ED simulator outputs. Each row shares coordinate limits. Reported R-squared values pool the 15 initial ages and do not quantify future generalization.', 'historical check / 15,000 records')

def grouped_boxes(ax,data,names,labels,ylabel):
    positions=[];values=[];cs=[]
    n=len(names);width=.72/n
    for i in range(len(labels)):
        for k,name in enumerate(names):positions.append(i+(k-(n-1)/2)*width);values.append(data[name][:,i]);cs.append(C[name])
    bp=ax.boxplot(values,positions=positions,widths=width*.82,whis=(5,95),showfliers=False,patch_artist=True,
        medianprops=dict(color='#172B36',lw=.9),boxprops=dict(lw=.55),whiskerprops=dict(lw=.6),capprops=dict(lw=.6),manage_ticks=False)
    for patch,c in zip(bp['boxes'],cs):patch.set_facecolor(c);patch.set_alpha(.65);patch.set_edgecolor(c)
    ax.set_xticks(range(len(labels)),labels);ax.set_ylabel(ylabel);grid(ax);ax.set_xlim(-.55,len(labels)-.45);ax.set_ylim(bottom=0)

def ages():
    f=fig(123);axes=f.subplots(2,1);f.subplots_adjust(left=.13,right=.98,bottom=.15,top=.87,hspace=.43)
    names=['S1','S2','S3','S4','Stack'];bins=[range(i,i+3) for i in range(0,15,3)];labels=['1-20','30-70','100-200','250-350','400-500']
    for j,ax in enumerate(axes):
        data={n:np.column_stack([np.abs((A['holdout_'+n]-A['holdout_truth']).reshape(1000,15,2)[:,list(b),j]*SCALE[j]).mean(1) for b in bins]) for n in names}
        grouped_boxes(ax,data,names,labels,'Site MAE ('+UNITS[j]+')');panel(ax,'('+chr(97+j)+') '+TARGETS[j])
        ax.set_xlabel('Initial stand age group (yr)')
    model_legend(f,names,anchor=(.55,.995));footer(f,'Each box contains 1,000 site means over three prescribed ages. Whiskers: 5th-95th percentiles.')
    save(f,'Fig03_error_by_initial_age','林龄分组误差箱线图',
        '15个初始林龄按每3个相邻设定合并为5组。每个站点先在组内3个林龄上计算平均绝对误差，再绘箱线图，因此每箱1,000个站点值。箱体为25%-75%分位数，中线为中位数，须线为5%-95%分位数，尾部点未逐一绘出。',
        'Age-stratified endpoint absolute errors. Each site contributes one mean absolute error over three adjacent prescribed initial ages in each bin. Boxes show the interquartile range, the median is marked, and whiskers show the fifth and ninety-fifth percentiles; tail observations are omitted from the display. Every box contains 1,000 site values.', 'historical check / grouped by site and initial age')

def horizon():
    f=fig(78);axes=f.subplots(1,2);f.subplots_adjust(left=.10,right=.98,bottom=.24,top=.86,wspace=.30)
    for j,ax in enumerate(axes):
        for n in ['S2','S3']:
            m=A['horizon_'+n+'_rmse'][:,j];ci=A['horizon_'+n+'_ci'][:,:,j]
            ax.plot(np.arange(1,41),m,color=C[n],label=n,ls='-' if n=='S3' else '--')
            ax.fill_between(np.arange(1,41),ci[0],ci[1],color=C[n],alpha=.14,lw=0)
        ax.scatter([40],[R['metrics']['val']['S1']['rmse_raw'][j]],marker='^',s=28,color=C['S1'],label='S1 endpoint',zorder=5)
        ax.set(xlabel='Forecast year',ylabel='RMSE ('+UNITS[j]+')',xlim=(1,41));grid(ax);panel(ax,'('+chr(97+j)+') '+TARGETS[j])
    axes[0].legend(frameon=False,loc='upper left');footer(f,'Validation: 338 sites × 15 ages. Shading: 95% site-bootstrap intervals; 1,000 resamples.')
    save(f,'Fig04_error_growth_over_40_years','40年预测误差变化',
        '两组V2均使用真实初态自由预测40年。逐年误差由保存的验证轨迹计算；只在计算各年评价值时截负，没有在反馈途中增加裁剪。阴影为站点重抽样区间。LightGBM仅有终点预测，故只在第40年画一个对照点。',
        'Error growth during free 40-year forecasting from the supplied initial state. The two GRU models use saved validation trajectories. Nonnegative projection is applied when evaluating each horizon, without modifying intermediate model feedback. Shading gives site-bootstrap percentile intervals. LightGBM is shown only at year 40 because it is an endpoint regressor.', 'validation / 338 sites')

def trajectories():
    f=fig(117);axes=f.subplots(2,3);f.subplots_adjust(left=.10,right=.98,bottom=.16,top=.87,wspace=.30,hspace=.43)
    indices=A['case_site_positions'];age=int(A['case_age_index']);yr=np.arange(41);q=['10th','50th','90th']
    for col,pos in enumerate(indices):
        row=int(pos)*15+age
        for j in range(2):
            ax=axes[j,col];initial=A['trajectory_initial'][row,j]*SCALE[j]
            truth=np.r_[initial,A['trajectory_truth'][row,:,j]*SCALE[j]]
            ax.plot(yr,truth,c='#172B36',label='ED reference',lw=1.4)
            for n in ['S2','S3']:ax.plot(yr,np.r_[initial,A['trajectory_'+n][row,:,j]*SCALE[j]],c=C[n],ls='--' if n=='S2' else '-',label=n)
            if j==0:panel(ax,f'({chr(97+col)}) {q[col]} error percentile')
            ax.set_xlabel('Forecast year');ax.xaxis.set_major_locator(ticker.MultipleLocator(20));grid(ax)
            if col==0:ax.set_ylabel(TARGETS[j]+' ('+UNITS[j]+')')
    axes[0,0].legend(frameon=False,loc='upper left',fontsize=8)
    footer(f,'Initial age = 50 yr. Sites selected nearest the 10th, 50th and 90th percentiles of pooled GRU trajectory error.')
    save(f,'Fig05_representative_trajectories','按误差分位选取的预测轨迹',
        '固定初始林龄50年，根据两组V2的40年综合误差，在338个验证站点中选取最接近10%、50%、90%误差分位的3个站点；不是按视觉效果挑选。黑线为ED参考轨迹，两种彩线为模型预测。单条确定性轨迹不绘制虚构置信带。',
        'Prespecified representative trajectory selection at initial age 50 years. Sites are nearest the tenth, fiftieth and ninetieth percentiles of the two-model pooled trajectory error among 338 validation sites. ED references and deterministic GRU predictions are shown without artificial uncertainty bands. Site ids are recorded in the analysis arrays.', 'validation / three objectively selected sites')

def beeswarm_offsets(x,bins=45,seed=0):
    rng=np.random.default_rng(seed);span=np.ptp(x);which=np.minimum(bins-1,((x-x.min())/(span+1e-10)*bins).astype(int));maxn=max(np.bincount(which,minlength=bins));offset=np.empty(len(x))
    for b in range(bins):
        indices=np.flatnonzero(which==b);rng.shuffle(indices);offset[indices]=(np.arange(len(indices))-(len(indices)-1)/2)/maxn*.72
    return offset

def shap():
    f=fig(164)
    for j,target in enumerate(['height','agb']):
        values=A['shap_group_'+target];importance=np.abs(values).mean(0);rank=np.argsort(importance)[-12:][::-1]
        bottom=.565 if j==0 else .105
        ax=f.add_axes([.315,bottom,.205,.355]);bee=f.add_axes([.58,bottom,.30,.355],sharey=ax)
        y=np.arange(12);ax.barh(y,importance[rank],color='#427797',height=.64)
        ax.set_yticks(y,[short_label(GROUPS[k]['label']) for k in rank]);ax.invert_yaxis();grid(ax,'x');ax.set_xlabel('Mean |SHAP| ('+UNITS[j]+')')
        ax.set_title('(a) Height' if j==0 else '(b) Aboveground biomass',loc='left',fontweight='bold',pad=8)
        for line,k in enumerate(rank):
            value=values[:,k];raw=A['shap_group_inputs'][:,k];sorted_raw=np.sort(raw)
            percentile=(np.searchsorted(sorted_raw,raw,'left')+np.searchsorted(sorted_raw,raw,'right')-1)/(2*max(1,len(raw)-1))
            bee.scatter(value,line+beeswarm_offsets(value,seed=k+13),c=percentile,cmap='coolwarm',vmin=0,vmax=1,s=2.2,alpha=.72,linewidths=0)
        bee.axvline(0,c='#77858F',lw=.7);bee.tick_params(axis='y',left=False,labelleft=False);bee.set_xlabel('Group SHAP value ('+UNITS[j]+')')
        bee.set_title('Grouped SHAP distributions',loc='left',fontweight='bold',pad=8)
        cax=f.add_axes([.90,bottom+.035,.010,.28]);cb=f.colorbar(cm.ScalarMappable(norm=colors.Normalize(0,1),cmap='coolwarm'),cax=cax,ticks=[0,.5,1]);cb.ax.set_yticklabels(['Low','Mid','High']);cb.set_label('Input percentile',fontsize=8)
    footer(f,'LightGBM before endpoint clipping. 96 held-out sites × 15 ages. Hourly slots grouped within each summary.')
    save(f,'Fig06_shap_importance_and_beeswarm','LightGBM分组SHAP重要性与蜂群图',
        '使用96个随机历史检查站点的全部15个林龄，共1,440条记录。对同一变量、同一汇总方式中的24个时段贡献先按正负相加，再计算分组贡献的平均绝对值。右侧每点为一条记录，颜色表示组内输入均值的百分位。图解释截负前的LightGBM输出，不代表V2或整个融合系统，也不证明环境因果效应。',
        'Grouped TreeSHAP explanations for the two unclipped LightGBM regressors using 96 randomly sampled historical-check sites and all 15 ages. Contributions of hourly slots are summed with their signs within each variable-summary group. Bars show mean absolute group contributions; beeswarm colors encode the percentile of mean input across the group slots. Grouped contributions remain additive. These are model explanations rather than causal effects.', 'historical check / SHAP sample of 1,440 records')

def dependence():
    f=fig(124);axes=f.subplots(2,2);f.subplots_adjust(left=.11,right=.88,top=.91,bottom=.15,hspace=.48,wspace=.40)
    choices=[('height','Initial height','Initial height (m)',1),('height','Specific humidity (mean)',r'Mean humidity (g kg$^{-1}$)',1000),
        ('agb','Initial AGB',r'Initial AGB (kg C m$^{-2}$)',1),('agb','Precipitation (mean)','Mean precipitation (mm / month)',1)]
    ages=np.expm1(A['shap_features'][:,415]);norm=colors.LogNorm(vmin=1,vmax=500)
    for i,(ax,(target,label,xlabel,factor)) in enumerate(zip(axes.flat,choices)):
        k=next(k for k,g in enumerate(GROUPS) if g['label']==label);x=A['shap_group_inputs'][:,k]*factor;y=A['shap_group_'+target][:,k]
        sc=ax.scatter(x,y,c=ages,norm=norm,cmap='viridis',s=3.5,alpha=.65,lw=0)
        ax.axhline(0,color='#98A4AD',lw=.6,ls='--');ax.set_xlabel(xlabel);ax.set_ylabel('Group SHAP ('+('m' if target=='height' else UNITS[1])+')')
        panel(ax,f'({chr(97+i)}) '+('Height' if target=='height' else 'AGB')+' attribution')
    cax=f.add_axes([.914,.28,.012,.48]);cb=f.colorbar(sc,cax=cax,ticks=[1,10,50,200,500]);cb.ax.set_yticklabels(['1','10','50','200','500']);cb.set_label('Initial age (yr)')
    footer(f,'Each point is one site-age record. Attributions describe the fitted LightGBM, with correlated inputs retained.')
    save(f,'Fig07_shap_dependence','关键初态与环境变量的SHAP依赖图',
        '展示初始树高、平均比湿、初始生物量及平均降水与相应分组SHAP贡献的关系，按初始林龄着色。变量名称依据原论文定义和本地数值一致性核对；小时绝对时刻尚未确认，故按变量组解释。图不等同于偏依赖实验或因果响应曲线。',
        'Selected grouped SHAP dependence plots, colored by prescribed initial stand age. Humidity is displayed in grams per kilogram and precipitation in mean monthly millimeters for the historical inputs. Correlated features are retained. These plots show attribution associations in the fitted model and do not represent intervention responses or partial-dependence estimates.', 'historical check / SHAP sample')

def ecdf(ax,x,color,label):
    x=np.sort(np.asarray(x));ax.plot(x,np.arange(1,len(x)+1)/len(x),color=color,label=label,lw=1.2)
def shift():
    f=fig(119);axes=f.subplots(2,3);f.subplots_adjust(left=.08,right=.98,bottom=.16,top=.88,wspace=.32,hspace=.56)
    with np.load(root/'artifacts/runs/20261026_101258_559556_v2_cg_52814/normalization.npz') as z:xmean=z['x_mean'];xstd=z['x_std']
    specs=[('env',[0],'Air temperature / training SD'),('env',list(range(8,32)),'CO2 / training channel SD'),('env',list(range(33,129,4)),'Humidity / training channel SD'),
        ('initial',[0],'Initial height (array units)'),('initial',[1],'Initial AGB (array units)'),('initial',[2],'Initial soil carbon (array units)')]
    cols={'Historical':'#3C5E70','ssp126':'#0072B2','ssp585':'#D55E00'}
    for i,(ax,(kind,ind,label)) in enumerate(zip(axes.flat,specs)):
        for tag in cols:
            key='shift_'+tag+('_environment' if kind=='env' else '_initial');v=A[key][:,ind]
            if kind=='env':v=(v-xmean[ind])/(xstd[ind]+1e-10)
            v=v.mean(1);ecdf(ax,v,cols[tag],tag)
        ax.set_xlabel(label);ax.set_ylim(0,1.02);grid(ax);panel(ax,f'({chr(97+i)}) '+['Air temperature','CO2','Specific humidity','Initial height','Initial AGB','Initial soil carbon'][i])
        if i%3==0:ax.set_ylabel('Cumulative fraction')
    axes[0,0].legend(frameon=False,loc='lower right');footer(f,'384 sites per domain; all 15 ages for initial states. Inputs kept as supplied; future units are not assumed.')
    save(f,'Fig08_historical_future_shift','历史与未来输入分布差异',
        '每个域抽取384个站点；初态保留全部15个林龄。环境汇总使用现有V2训练统计进行比较，CO₂和比湿在各时段标准化后求均值；该分母并非汇总量自身的标准差。未来初态只按数组原值展示，不擅自反标准化。分布差异可能同时反映情景变化和编码差异，不能仅由图判断生态变化原因。',
        'Empirical distribution functions for historical training and two future-input domains, using 384 sampled sites per domain. Environmental channel summaries use the frozen V2 training means and channel standard deviations, followed by averaging over hourly slots where applicable. Initial states retain all 15 ages and are displayed as supplied. Future encoding and units remain unconfirmed, so distribution differences are diagnostic rather than attributed to ecological change alone.', 'sampled historical training / future inputs')

def future_zeros():
    f=fig(81);axes=f.subplots(1,2);f.subplots_adjust(left=.14,right=.85,top=.88,bottom=.20,wspace=.45)
    for j,ax in enumerate(axes):
        v=np.array([[R['future_distributions'][n][s]['zero_fraction'][j]*100 for s in ['ssp126','ssp585']] for n in NAMES])
        im=ax.pcolormesh(np.arange(3)-.5,np.arange(7)-.5,v,cmap='YlGnBu',vmin=0,vmax=100,shading='flat',edgecolors='white',linewidth=.2)
        ax.set_xlim(-.5,1.5);ax.set_ylim(5.5,-.5)
        ax.set_xticks([0,1],['SSP126','SSP585']);ax.set_yticks(range(6),NAMES);panel(ax,'('+chr(97+j)+') '+TARGETS[j])
        for row in range(6):
            for col in range(2):ax.text(col,row,f'{v[row,col]:.1f}%',ha='center',va='center',fontsize=9,color='white' if v[row,col]>60 else '#183747')
    cax=f.add_axes([.90,.27,.015,.53]);cb=f.colorbar(im,cax=cax);cb.set_label('Final zero predictions (%)')
    footer(f,'All 6,171 sites × 15 ages per scenario. Stack is exploratory and has not been submitted. Zero fraction is not error rate.')
    save(f,'Fig09_future_zero_prediction_fraction','未来情景的最终零预测比例',
        '每种情景使用全部6,171个站点和15个林龄。S1-S5由已封存预测计算；Stack由在全部1,000个历史检查站点上拟合的最终第二层模型进行探索性推理，尚未提交。零值比例是输出分布特征，不是错误率，也不能证明零值都不合理。',
        'Fraction of final predictions equal to zero after endpoint projection, using all 6,171 sites and 15 ages per future scenario. S1-S5 use the frozen prediction archive; Stack uses the final meta-regressor fitted to the 1,000 historical-check sites and is exploratory. No future labels are used. Zero fraction is a distribution diagnostic, not a forecast error rate.', 'all future inputs / no future labels')

def draw_land(ax):
    geo=json.loads((sources/'ne_110m_land.geojson').read_text(encoding='utf-8'));segments=[]
    for feature in geo['features']:
        geom=feature['geometry'];polys=geom['coordinates'] if geom['type']=='MultiPolygon' else [geom['coordinates']]
        for poly in polys:
            for ring in poly:segments.append(np.asarray(ring))
    ax.add_collection(LineCollection(segments,colors='#AEB8BE',linewidths=.35,zorder=1))
    ax.set(xlim=(-180,180),ylim=(-60,85));ax.set_xticks([-120,-60,0,60,120]);ax.set_yticks([-30,0,30,60]);ax.set_xlabel('Longitude (°)');ax.set_ylabel('Latitude (°)')
    ax.grid(color='#E4E8EB',lw=.4)

def spatial():
    f=fig(141);top=f.add_axes([.10,.52,.87,.40]);bottom=f.add_axes([.10,.12,.87,.28])
    draw_land(top);eligible=S['eligible'];col=S['pft'];lat=S['lat'];lon=S['lon']
    for k in range(4):
        mask=eligible&(col==k);top.scatter(lon[mask],lat[mask],s=1.2,c=PFT_COL[k],label=PFT[k],lw=0,zorder=2)
    panel(top,'(a) Dominant mapped forest type at eligible CG cells');top.legend(loc='upper center',bbox_to_anchor=(.5,1.02),ncol=4,frameon=False,markerscale=3,handletextpad=.3)
    splitcols=['#557D99','#D59A53','#438A70'];positions=[];values=[];cols=[]
    for k in range(4):
        for s in range(3):
            values.append(S['elevation_m'][eligible&(col==k)&(S['split']==s)]);positions.append(k+(s-1)*.22);cols.append(splitcols[s])
    bp=bottom.boxplot(values,positions=positions,widths=.17,whis=(5,95),showfliers=False,patch_artist=True,manage_ticks=False,
        medianprops=dict(color='#203542',lw=.85),boxprops=dict(lw=.6),whiskerprops=dict(lw=.6),capprops=dict(lw=.6))
    for patch,c in zip(bp['boxes'],cols):patch.set_facecolor(c);patch.set_alpha(.7)
    bottom.set_xticks(range(4),PFT);bottom.set_ylabel('Mean elevation (m)');bottom.set_xlim(-.5,3.5);grid(bottom);panel(bottom,'(b) Elevation by mapped forest type and data split')
    from matplotlib.patches import Patch
    bottom.legend(handles=[Patch(facecolor=c,label=n,alpha=.7) for c,n in zip(splitcols,['Training','Validation','Historical check'])],frameon=False,ncol=3,loc='upper right')
    footer(f,'Context maps: GFAD v1.1 and WorldClim 2.1 elevation. Eligible CG cells: 11,869 / 54,152; no auxiliary model inputs added.')
    save(f,'Fig10_elevation_by_forest_type','外部林型与海拔分组箱线图',
        '辅助林型来自GFAD v1.1，代表2000-2010年观测背景，并不是ED模拟器内部林型标签。按年龄层合并4类PFT比例，筛选森林占比至少10%、主导类型占森林比例至少60%的网格。WorldClim海拔以有效像元面积加权汇总到0.5°。仅11,869个CG站点满足筛选；各组数量和来源哈希另表列出。箱体为四分位范围，须线为5%-95%分位数。',
        'Contextual forest-type and elevation distributions at CG grid cells. GFAD v1.1 PFT fractions, representing the 2000-2010 era, are summed over age classes. Cells require forest fraction at least 0.10, dominant share at least 0.60 and valid elevation. WorldClim 2.1 elevation is area-weighted from valid 10-arc-minute pixels to the 0.5-degree grid. Eligible cells number 11,869 of 54,152. These are auxiliary context maps, not ED internal vegetation labels or added training inputs.', 'mapped context / 11,869 eligible historical sites')

def forest_errors():
    f=fig(110);axes=f.subplots(2,1);f.subplots_adjust(left=.12,right=.98,bottom=.16,top=.87,hspace=.46)
    ids=A['holdout_ids'];ok=S['eligible'][ids];pft=S['pft'][ids];names=['S1','S2','S3','S4','Stack']
    counts=[int(np.sum(ok&(pft==i))) for i in range(4)];labels=[p+'\n'+f'n={n}' for p,n in zip(PFT,counts)]
    for j,ax in enumerate(axes):
        vals=[];pos=[];cols=[]
        for i in range(4):
            for k,n in enumerate(names):
                error=np.abs((A['holdout_'+n]-A['holdout_truth']).reshape(1000,15,2)[:,:,j]*SCALE[j]).mean(1)
                vals.append(error[ok&(pft==i)]);pos.append(i+(k-2)*.14);cols.append(C[n])
        bp=ax.boxplot(vals,positions=pos,widths=.115,whis=(5,95),showfliers=False,patch_artist=True,manage_ticks=False,
            medianprops=dict(color='#203542',lw=.8),boxprops=dict(lw=.5),whiskerprops=dict(lw=.6),capprops=dict(lw=.6))
        for p,c in zip(bp['boxes'],cols):p.set_facecolor(c);p.set_alpha(.65)
        ax.set_xticks(range(4),labels);ax.set_ylabel('Site MAE ('+UNITS[j]+')');ax.set_ylim(bottom=0);grid(ax);panel(ax,'('+chr(97+j)+') '+TARGETS[j])
    model_legend(f,names,anchor=(.55,.99));footer(f,'Each value averages 15 ages at one site. Only 209 / 1,000 historical-check sites satisfy the contextual PFT filter.')
    save(f,'Fig11_error_by_mapped_forest_type','不同背景林型下的模型误差',
        '仅使用满足外部林型与海拔筛选条件的209个历史检查站点。ENF、DNF、DBF、EBF分别为93、17、20、79个站点；每站点先对15个初始林龄求平均绝对误差，再绘分布。少数组样本较少，该图不能代表全部站点，也不能将组间差异单独归因于林型。',
        'Site-level endpoint absolute errors stratified by mapped dominant forest type. Each value averages the 15 prescribed initial ages. The eligible historical-check subset contains 93 ENF, 17 DNF, 20 DBF and 79 EBF sites. Boxes and whiskers show the interquartile range and fifth-ninety-fifth percentiles. This contextual subset does not represent all CG sites, and between-group differences are not attributable to forest type alone.', 'historical-check mapped subset / 209 sites')

def heatmap(ax,v,rows,columns,norm,cmap='YlOrRd',decimals=2):
    im=ax.pcolormesh(np.arange(v.shape[1]+1)-.5,np.arange(v.shape[0]+1)-.5,v,norm=norm,cmap=cmap,shading='flat',edgecolors='white',linewidth=.2)
    ax.set_xlim(-.5,v.shape[1]-.5);ax.set_ylim(v.shape[0]-.5,-.5)
    ax.set_xticks(range(len(columns)),columns);ax.set_yticks(range(len(rows)),rows)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):ax.text(j,i,f'{v[i,j]:.{decimals}f}',ha='center',va='center',fontsize=8,color='white' if norm(v[i,j])>.66 else '#263C49')
    return im
def sensitivity():
    f=fig(163);axes=f.subplots(3,2);f.subplots_adjust(left=.18,right=.84,bottom=.13,top=.94,wspace=.50,hspace=.62)
    rows=['Temperature','Water','CO2','Solar radiation','Wind','Soil properties'];cols=['1-10','11-20','21-30','31-40']
    normalizations=[]
    for target in range(2):
        matrices=[O[m+'_change_raw'][:,:,target] for m in ['direct','recursive']]
        init_matrix=np.stack([O[m+'_initial_change_raw'][:,target] for m in ['direct','recursive']],axis=1)
        lo=min(v.min() for v in [*matrices,init_matrix]);hi=max(v.max() for v in [*matrices,init_matrix]);norm=colors.LogNorm(vmin=max(lo,.005),vmax=hi)
        normalizations.append(norm)
        for k,mode in enumerate(['direct','recursive']):
            ax=axes[target,k];im=heatmap(ax,matrices[k],rows,cols,norm)
            panel(ax,f'({chr(97+target*2+k)}) '+('S3 direct' if k==0 else 'S2 recursive')+' / '+('height' if target==0 else 'AGB'))
            ax.set_xlabel('Replaced forecast years')
        cax=f.add_axes([.90,.704 if target==0 else .416,.013,.19]);cb=f.colorbar(im,cax=cax);cb.set_label('Mean |Δ prediction| ('+UNITS[target]+')',fontsize=8)
    for target,ax in enumerate(axes[2]):
        v=np.stack([O[m+'_initial_change_raw'][:,target] for m in ['direct','recursive']],axis=1)
        norm=normalizations[target]
        im=heatmap(ax,v,['Height','AGB','Soil C','LAI','GPP','NPP','Rh'],['S3 direct','S2 recursive'],norm)
        panel(ax,f'({chr(101+target)}) Initial states / '+('height' if target==0 else 'AGB'))
    footer(f,'64 historical-check sites × 15 ages. Replace selected inputs by training means. Colors use log scales; values use raw units.')
    save(f,'Fig12_v2_grouped_sensitivity','V2分时间段及初态敏感性热图',
        '固定两组V2权重，在64个历史检查站点及全部15个林龄上逐一替换预先指定输入组。环境组在一个10年时间段内替换为训练均值；初态测试同时更新受影响的初始残差基值。单元格为终点预测相对于未扰动预测的平均绝对变化。它不是SHAP或因果效应；替换可能产生训练分布之外的组合，各变量组的大小也不同。每个目标的环境与初态面板共用同一对数色标。',
        'Frozen-GRU grouped mean-replacement sensitivity on 64 historical-check sites with all 15 ages. One environmental group is replaced by its training mean within one decade; initial-state tests also update the dependent initial target base. Cells report mean absolute endpoint prediction changes in target units. A single logarithmic normalization is shared by all environmental and initial-state panels for each target. Group sizes differ and constructed replacements may break input correlations. These are sensitivity diagnostics, not SHAP values or causal effects.', 'frozen V2 perturbation experiment / 960 trajectories')

def stacking_method():
    f=fig(119);ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,180),ylim=(119,0));ax.axis('off')
    def box(x,y,w,h,text,fill='#EDF3F8',edge='#55778F'):
        ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,fc=fill,ec=edge,lw=.75));ax.text(x,y,text,ha='center',va='center',fontsize=8.3,linespacing=1.2)
    def arrow(points,ls='-',c='#405463'):
        from matplotlib.path import Path as MP
        path=MP(points,[MP.MOVETO]+[MP.LINETO]*(len(points)-1));ax.add_patch(FancyArrowPatch(path=path,arrowstyle='-|>',mutation_scale=7,lw=.8,ls=ls,color=c))
    ax.text(4,5,'(a) Fixed base predictors and learned second stage',fontsize=9,weight='bold')
    box(24,32,40,31,'Historical forcing\nand initial states\nSame held-out sites')
    for y,n,title in [(19,'S1','LightGBM (S1)'),(34,'S2','Recursive GRU (S2)'),(49,'S3','Direct GRU (S3)')]:
        box(77,y,47,12,title+'\n2 projected endpoints',fill='#EEF4F8')
        arrow([(44,32),(49,32),(49,y),(53.5,y)])
        arrow([(100.5,y),(106,y),(106,34),(111,34)])
    box(122,34,22,21,'Concat.\n6 values',fill='#F2F3F4',edge='#78858C')
    box(157,34,38,21,'Ridge meta-model\n6 → 2\nFinal max(·, 0)',fill='#F6F1E3',edge='#99824B')
    arrow([(133,34),(138,34)])
    ax.text(4,62,'Base training: 52,814 sites. All 1,000 meta-level sites excluded from base fitting.',fontsize=8.2)
    ax.text(4,74,'(b) Five-fold cross-fitting of the meta-model',fontsize=9,weight='bold')
    for i in range(5):
        ax.text(4,83+i*5,f'Fold {i+1}',fontsize=8,va='center')
        for j in range(5):ax.add_patch(Rectangle((24+j*18,80.7+i*5),17.3,4,fc='#D69D59' if i==j else '#7299B6',ec='white',lw=.3))
    box(146,94,55,24,'800 sites: fit Ridge\n200 sites: evaluate\nAll 15 ages stay together',fill='#F5F7F8',edge='#8798A1')
    ax.text(4,113,'Blue: meta-training; orange: meta-evaluation. Repeat to obtain predictions for all 1,000 sites.',fontsize=8)
    save(f,'Fig13_cross_fitted_stacking_design','真实两层融合与评价划分',
        '基础模型保持冻结，在52,814个站点上训练，1,000个历史检查站点均未参与基础模型拟合。第二层使用3个基础模型的6项截负终点预测，固定Ridge系数惩罚为1。将1,000站点分成5折，每次用800站点训练第二层、200站点评价；所有林龄随站点一起划分。它不是基础模型五折重训，也不是新的盲测。',
        'Two-stage holdout stacking with site-group cross-fitting of the meta-regressor. Frozen base models are fitted on 52,814 sites, excluding all 1,000 meta-level sites. A fixed-alpha Ridge meta-regressor consumes six projected base predictions. Each fold fits the meta-model on 800 sites and predicts 200 different sites, retaining all 15 ages together. Bases are not refitted by fold. This is secondary historical analysis, not a new blind test or a public submission.', 'supplementary meta-learning experiment / 5 site folds')

def grouped_shapley_importance():
    if G is None:return
    f=fig(139);axes=f.subplots(2,1);f.subplots_adjust(left=.22,right=.98,top=.88,bottom=.14,hspace=.39)
    order=[6,0,1,2,3,4,5];labels=['Initial states (7)','Temperature','Water','CO2','Solar radiation','Wind','Soil properties'];names=NAMES[:5]
    for target,ax in enumerate(axes):
        for k,n in enumerate(names):
            y=np.arange(7)+(k-2)*.135;imp=np.abs(G[n+'_phi'][:,:,target]).mean(0)[order];small=np.abs(G[n+'_phi_bg8'][:,:,target]).mean(0)[order]
            ax.barh(y,imp,height=.115,color=C[n],alpha=.8)
            ax.scatter(small,y,s=9,facecolor='white',edgecolor=C[n],lw=.75,zorder=3)
        ax.set_yticks(range(7),labels);ax.invert_yaxis();grid(ax,'x');ax.set_xlabel('Mean |grouped Shapley| ('+UNITS[target]+')')
        panel(ax,'('+chr(97+target)+') '+TARGETS[target]+' / common reference set')
    model_legend(f,names,anchor=(.60,.99));footer(f,'All 128 coalitions. Bars: 16 training-reference sites; open circles: first 8. Age held fixed at 10, 70 or 200 yr.')
    save(f,'Fig14_grouped_shapley_all_candidates','V2及融合模型的分组Shapley对比',
        '在32个随机历史检查站点的10、70、200年初始林龄上，固定林龄，将6类环境输入与7项初态整体构成7个变量组。逐一计算全部128种组合，在16个训练参考站点上求平均，得到固定分组和参考样本下的分组Shapley值。实心条使用16个参考站点，空心圆使用前8个，展示参考选择敏感性。S1-S5使用相同定义，并解释最终截负及固定融合后的预测。它不是所有原始变量的条件SHAP或环境因果效应。',
        'Matched grouped interventional Shapley explanations for S1-S5. All 128 coalitions of six forcing groups and one joint initial-state group are enumerated at 32 historical-check sites and initial ages 10, 70 and 200 years. Age is held fixed; reference states at that same age come from 16 training sites. Bars use all 16 references and open circles the first eight. Values are exact for this finite grouped empirical game and explain projected candidate outputs. Correlated-input hybrids, grouping and reference selection affect interpretation; these are not raw-feature conditional SHAP values or causal effects.', 'grouped attribution experiment / 96 foreground trajectories')

def grouped_shapley_distributions():
    if G is None:return
    f=fig(133);axes=f.subplots(2,2);f.subplots_adjust(left=.20,right=.98,top=.88,bottom=.14,wspace=.20,hspace=.42)
    order=[6,0,1,2,3,4,5];labels=['Initial states (7)','Temperature','Water','CO2','Solar radiation','Wind','Soil properties']
    ages=G['initial_ages'];agecolors={10:'#4477AA',70:'#AA66AA',200:'#CCAA44'}
    for target in range(2):
        limit=max(np.abs(G[n+'_phi'][:,:,target]).max() for n in ['S3','S4'])*1.07
        for col,n in enumerate(['S3','S4']):
            ax=axes[target,col]
            for row,k in enumerate(order):
                values=G[n+'_phi'][:,k,target];jitter=beeswarm_offsets(values,bins=20,seed=k+2)
                for age,c in agecolors.items():
                    mask=ages==age;ax.scatter(values[mask],row+jitter[mask],c=c,s=6,alpha=.8,lw=0)
            ax.axvline(0,color='#91A0AB',lw=.7);ax.set_yticks(range(7),labels if col==0 else []);ax.invert_yaxis();ax.set_xlim(-limit,limit)
            ax.set_xlabel('Grouped Shapley ('+UNITS[target]+')');panel(ax,f'({chr(97+target*2+col)}) '+n+' / '+('height' if target==0 else 'AGB'))
    from matplotlib.lines import Line2D
    f.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=str(age)+' yr',markersize=3) for age,c in agecolors.items()],ncol=3,loc='upper center',bbox_to_anchor=(.60,.99),frameon=False,title='Fixed initial age',title_fontsize=8.5)
    footer(f,'32 foreground sites × 3 ages; 16 training-reference sites. Positive values raise predictions relative to the age-specific reference.')
    save(f,'Fig15_v2_fusion_shapley_distributions','最佳V2与融合模型的归因分布',
        '采用图14相同的分组方式和参考样本，展示当前公开榜最佳S3及S4的归因分布。每点为一个站点与固定林龄，颜色只表示林龄，不表示混合单位的环境变量大小。横向零点是该林龄下参考模型输出。S4归因与两组V2归因的等权平均一致，已做数值核验。初态整体归为一组，因此不能在本图分辨7项初态各自贡献。',
        'Grouped Shapley distributions for the public-best direct GRU (S3) and the fixed two-GRU ensemble (S4), using the finite empirical game in Figure 14. Points represent site-age trajectories and colors denote fixed initial age, not mixed-unit group input values. Zero is the age-specific reference expectation. S4 attribution linearity is verified against the mean of its two projected GRU base functions. The seven initial states form one joint player and are not individually separated here.', 'grouped attribution experiment / S3 and S4')

def write_tables():
    with (out/'tables/model_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['model','competition_mse','height_RMSE_m','AGB_RMSE_kgC_m2','height_MAE_m','AGB_MAE_kgC_m2','height_R2','AGB_R2','public_MSE_display'])
        for n in NAMES:
            m=R['metrics']['holdout'][n];writer.writerow([n,m['mse'],*m['rmse_raw'],*m['mae_raw'],*m['r2'],R['public_scores'].get(n,'not submitted')])
    with (out/'tables/shap_group_importance.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['group','height_mean_abs_SHAP_m','AGB_mean_abs_SHAP_kgC_m2','input_columns'])
        for i,g in enumerate(GROUPS):w.writerow([g['label'],float(np.abs(A['shap_group_height'][:,i]).mean()),float(np.abs(A['shap_group_agb'][:,i]).mean()),','.join(map(str,g['columns']))])
    shutil.copy2(analysis/'feature_dictionary_136.csv',out/'tables/feature_dictionary_136.csv')
    with (out/'tables/spatial_group_counts.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['mapped_PFT','expanded_train_sites','validation_sites','historical_check_sites'])
        for p in PFT:w.writerow([p,*SP['counts'][p].values()])
    if G is not None:
        with (out/'tables/grouped_shapley_candidates.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(['candidate','group','height_mean_abs_16ref_m','AGB_mean_abs_16ref_kgC_m2','height_mean_abs_8ref_m','AGB_mean_abs_8ref_kgC_m2'])
            for n in NAMES[:5]:
                for i,name in enumerate(['Temperature','Water','CO2','Solar radiation','Wind','Soil properties','Initial states (7)']):w.writerow([n,name,*np.abs(G[n+'_phi'][:,i]).mean(0),*np.abs(G[n+'_phi_bg8'][:,i]).mean(0)])

def write_documents():
    stack=R['metrics']['holdout']['Stack']['mse'];s4=R['metrics']['holdout']['S4']['mse'];diff=R['stack_vs_S4']
    lines=['# CarbonGlobe论文分析图组','',
        f'本图组使用实际保存的模型与预测，并补做第二层融合、V2输入敏感性和分组Shapley实验。{len(figures)}幅多面板图覆盖性能、误差、时间变化、SHAP、未来分布、林型与海拔、融合实验设计。',
        '', '## 打开与排版','',
        '- [离线浏览全部图](论文分析图组_浏览.html)。',
        '- [合并PDF图册](CarbonGlobe_evidence_figures.pdf)用于审阅；投稿时使用`pdf/`中对应的单幅图。',
        '- `svg/`保留可编辑文字；`png/`为600 dpi；`preview/`只作快速浏览。',
        '- 每图按180 mm宽度绘制，常用字号8-9 pt。应按模板通栏放置；缩成单栏会导致文字过小。',
        '- `captions_en.txt`是英文图注，本文提供中文解释。`tables/`含指标、变量字典和分组数量。',
        '', '主文建议优先使用性能图、预测密度图、误差随年份变化图、SHAP图与融合实验设计。其余图可按研究问题放补充材料。图多不代表主文需要全部使用。',
        '', '## 新增实验及主要结果','',
        f'1. **第二层融合已经实际拟合。** 固定3个基础模型，对未参与基础模型训练的1,000个站点做第二层五折交叉拟合。Stack综合MSE为{stack:.6f}，S4为{s4:.6f}；Stack相对S4高{(stack/s4-1)*100:.2f}%。两者差值的站点重抽样95%区间为[{diff["ci95"][0]:.6f}, {diff["ci95"][1]:.6f}]，不支持宣称Stacking已优于S4。',
        '2. **LightGBM SHAP已计算并核验加和。** 96站点×15林龄，分别解释两项目标；截负前贡献之和与原模型预测一致，最大误差小于1e-6个比赛尺度单位。初始树高与初始生物量占据重要位置。',
        '3. **V2敏感性实验已完成。** 对64个历史检查站点的全部15个林龄，按变量组和10年时间段替换输入；另逐项替换7个初态。没有更新V2参数。它是均值替换敏感性，不是SHAP或因果效应。',
        '4. **林型与海拔资料已经补充。** GFAD v1.1提供4类森林功能型，WorldClim 2.1提供海拔。筛选后11,869个CG站点可用于背景分组，其中历史检查集仅209个；图中明确显示数量，避免把子集结论推到全部站点。',
        '5. **当前最佳V2与融合模型也有各自归因。** 对7个预先定义变量组枚举全部128种组合，在32个历史检查站点、3个固定初始林龄和16个训练参考站点上计算分组Shapley。S1-S5使用同一有限参考定义；检查贡献加和，并验证S4/S5归因的线性关系。额外保留8个参考站点的结果，展示参考选择带来的变化。',
        '参考站点从8个增加到16个时，各模型重要性向量的相对变化约为树高17%-22%、生物量3%-13%。因此图14-15用于描述指定分组和参考设定下的模型依赖，尚不能宣称全球归因数值已稳定。主文解释应保留这些设定和样本范围。',
        '', '## 已核对的名称与空间关系','',
        '136项环境变量的名称、数量、单位来自CarbonGlobe论文附录表2。以下列索引均从0开始：实际数组在索引33-128按“比湿、气温、辐射、风速”交错存放24个时段，并非先存完一种变量再存另一种。月均气温与24项小时气温均值的最大差约3.05e-5 K；土壤参数m=1-1/n的最大差约4.03e-8；7项土壤属性在时间上不变。',
        '目前该列映射由论文定义与数值一致性共同支持，尚未取得作者逐列生成清单；小时槽的绝对时刻起点未确认。因此SHAP优先在变量组内汇总，不解释某个具体UTC小时。详见变量字典和来源记录。',
        'CG的360×720掩膜非零单元按行展开后，三个原始训练/验证/测试编号均与掩膜类别完全一致。经纬度方向与作者官网代码核对。GFAD经纬度与0.5°中心坐标逐点一致；海拔用有效像元面积权重聚合到同一网格。',
        'ENF=常绿针叶林，DNF=落叶针叶林，DBF=落叶阔叶林，EBF=常绿阔叶林。类型编号按NetCDF全局属性次序及亚马孙、刚果、西伯利亚、加拿大、美国东部5处数据分布复核。外部背景林型不等于模拟器内部植被类型；它们没有被加入现有模型训练。',
        '', '## 阅读边界','',
        '- 历史检查集以前已经查看过，所以这次是补充分析，不能称作新盲测。第二层交叉拟合只保证对应站点不参与该折第二层训练。',
        '- 误差线按站点重抽样，并保留15个林龄；没有重复训练所有模型，不能将其称为跨随机种子稳定性。空间相关仍可能影响区间。',
        '- 参考值是ED模拟标签，不是实地测量。未来隐藏标签不可见，未来图只有输入、预测分布和公开榜整体分数。',
        '- SHAP解释截负前的LightGBM，分组贡献先保留正负相加；这不是整个融合模型的SHAP，也不是环境因果关系。',
        '- 图14-15另行解释了V2与融合后的函数。它们对7个组、固定林龄、有限训练参考集的游戏做精确枚举；不是对全部相关原始变量的条件SHAP。图6与图14的分组、参考和年龄设定不同，不能把贡献大小直接对等比较。',
        '- 未来输入的编码与单位仍有未解问题；输入按原值使用。分布差异图不擅自应用未经证实的反标准化。',
        '- 海拔与林型资料仅用于描述和分层评价，未改变原始数据、已封存模型或原提交文件。',
        '', '## 图注与索引','']
    for i,g in enumerate(figures,1):
        lines += [f'### 图{i}：{g["title"]}','',g['caption_zh'],'',f'**English caption.** {g["caption_en"]}','',
            f'![{g["title"]}](preview/{g["slug"]}.png)','',f'[PDF](pdf/{g["slug"]}.pdf) · [SVG](svg/{g["slug"]}.svg) · [600 dpi PNG](png/{g["slug"]}.png)','']
    lines += ['## 数据和方法来源','',
        '- [CarbonGlobe论文及附录](https://proceedings.neurips.cc/paper_files/paper/2025/file/0b82662b6c32e887bb252a74d8cb2d5e-Paper-Datasets_and_Benchmarks_Track.pdf)。',
        '- [GFAD v1.1：Poulter等，2019，CC BY 4.0](https://doi.pangaea.de/10.1594/PANGAEA.897392)。',
        '- [WorldClim 2.1海拔数据及引用说明](https://www.worldclim.org/data/worldclim21.html)。',
        '- [Natural Earth 1:110m陆地边界](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_110m_land.geojson)。',
        '- [LightGBM特征贡献接口](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Booster.html#lightgbm.Booster.predict)。',
        '- [SHAP全枚举方法说明](https://shap.readthedocs.io/en/latest/generated/shap.ExactExplainer.html)。本项目7组归因由随附脚本枚举计算，并未把树模型解释结果移用于V2。',
        '', '公开地图只下载到单独分析目录。NOAA海拔服务连接失败后，改用WorldClim官方小型栅格。完整哈希与处理说明见`analysis/spatial_provenance.json`。','']
    (out/'论文分析图组_报告.md').write_text('\n'.join(lines),encoding='utf-8')
    (out/'captions_en.txt').write_text('\n\n'.join(f'Figure {i}. {g["caption_en"]}' for i,g in enumerate(figures,1))+'\n',encoding='utf-8')
    (out/'制作与实验日志.md').write_text('\n'.join(['# 制作与实验日志','',
        '日期：'+datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        '', '- 核对论文变量表、模型配置与本地数组的数值特征。',
        '- 读取已有预测，以站点为单位计算误差、分组分布和重抽样区间。',
        '- 实际补做Ridge第二层五折交叉拟合，保留未优于S4的结果。',
        '- 计算两套LightGBM的TreeSHAP；检查贡献加和，并分组汇总小时槽。',
        '- 冻结V2参数，完成6组环境×4时段及7项初态的敏感性实验。',
        '- 下载公开GFAD和WorldClim，核对坐标、网格、缺失值和分组样本数。',
        '- 冻结基础模型，枚举7变量组的128种组合，计算V2及S4/S5函数自己的分组Shapley。',
        f'- 统一字号、线宽、单位和配色，导出{len(figures)}幅PDF/SVG/600 dpi PNG。',
        '- PDF最终渲染、图中文字和文件完整性检查结果另见质量检查记录。',
        '- 未上传数据、提交Kaggle或推送GitHub；原始数据、封存预测与基础模型保持原状。','']),encoding='utf-8')
    cards=[{k:g[k] for k in ['slug','title','caption_zh']} for g in figures]
    buttons=''.join(f'<button data-i="{i}">{i+1:02d} · {html.escape(g["title"])}</button>' for i,g in enumerate(figures))
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CarbonGlobe论文分析图组</title>
<style>body{margin:0;background:#f1f4f6;color:#173142;font:15px/1.65 Arial,"Microsoft YaHei",sans-serif}header{background:white;padding:20px 28px;border-bottom:1px solid #d8e0e6}h1{font-size:25px;margin:0}.layout{max-width:1600px;margin:auto;display:grid;grid-template-columns:285px 1fr;gap:20px;padding:20px}nav{display:flex;flex-direction:column;gap:7px}button{font:inherit;padding:11px;text-align:left;border:1px solid #d6dfe5;background:white;border-radius:4px;cursor:pointer}button.active{background:#e6eff6;border-color:#527e9e}main{background:white;border:1px solid #d6dfe5;padding:18px}img{width:100%;height:auto}a{color:#22618a;margin-right:16px}#caption{padding-top:12px;border-top:1px solid #ddd}small{color:#526a7b}@media(max-width:850px){.layout{display:block}nav{margin-bottom:15px}}</style>
<header><h1>CarbonGlobe论文分析图组</h1><small>实际模型与补充实验 · 多面板图组 · 可离线浏览 · 180 mm排版 · 附中英文图注与数据来源</small></header>
<div class="layout"><nav>BUTTONS</nav><main><p><a id="pdf">单图PDF</a><a id="svg">SVG矢量图</a><a id="png">600 dpi PNG</a><a href="CarbonGlobe_evidence_figures.pdf">合并图册</a><a href="论文分析图组_报告.md">报告</a></p><img id="figure"><p id="caption"></p></main></div>
<script>const figures=DATA;let buttons=[...document.querySelectorAll('button')];function show(i){let f=figures[i];document.getElementById('figure').src='svg/'+f.slug+'.svg';document.getElementById('figure').alt=f.title;document.getElementById('caption').textContent=f.caption_zh;for(let ext of ['pdf','svg','png'])document.getElementById(ext).href=ext+'/'+f.slug+'.'+ext;buttons.forEach((b,j)=>b.classList.toggle('active',j===i));location.hash=String(i)}buttons.forEach((b,i)=>b.onclick=()=>show(i));let i=Number(location.hash.slice(1));show(Number.isInteger(i)&&i>=0&&i<figures.length?i:0);</script></html>'''
    (out/'论文分析图组_浏览.html').write_text(page.replace('BUTTONS',buttons).replace('DATA',json.dumps(cards,ensure_ascii=False).replace('</','<\\/')),encoding='utf-8')

with PdfPages(out/'CarbonGlobe_evidence_figures.pdf',metadata={'Title':'CarbonGlobe: performance, explanations and supplementary experiments','Author':'CarbonGlobe2026 project'}) as atlas:
    for fn in [performance,parity,ages,horizon,trajectories,shap,dependence,shift,future_zeros,spatial,forest_errors,sensitivity,stacking_method,grouped_shapley_importance,grouped_shapley_distributions]:fn()
write_tables();write_documents()
(out/'figure_index.json').write_text(json.dumps(figures,ensure_ascii=False,indent=2),encoding='utf-8')
(out/'layout_checks.json').write_text(json.dumps(layout_records,ensure_ascii=False,indent=2),encoding='utf-8')
for p in [Path(__file__),Path(__file__).with_name('paper_analysis.py'),Path(__file__).with_name('v2_sensitivity.py'),Path(__file__).with_name('spatial_covariates.py'),Path(__file__).with_name('fetch_public_covariates.py'),Path(__file__).with_name('grouped_shapley.py')]:shutil.copy2(p,out/'figure_source'/p.name)
print(json.dumps({'figures':len(figures),'output':str(out)},ensure_ascii=False),flush=True)
