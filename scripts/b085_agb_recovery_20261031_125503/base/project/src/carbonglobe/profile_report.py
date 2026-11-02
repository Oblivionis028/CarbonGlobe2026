"""Build checked candidate CSVs and a compact evolving experiment report."""
from pathlib import Path
import csv
import shutil
import zipfile
import numpy as np
from .core import AGES, SCALE, now, metric, sha256
from .profile_data import ARMS, distribution, source_preserved, read_json, write_json


def report(cfg,suite,tag='latest'):
    from .submission_batch import write_candidate
    suite=Path(suite);output=Path(cfg['output']);output.mkdir(parents=True,exist_ok=True)
    delivery=output/'提交候选';delivery.mkdir(exist_ok=True)
    truth=np.load(Path(cfg['cache'])/'val_target.npy',mmap_mode='r')
    held=np.load(Path(cfg['cache'])/'holdout_target.npy',mmap_mode='r')
    candidates=[];groups={}
    for family,pattern in [('LGB','lgb_seed*'),('GRU','gru_history40_seed*')]:
        runs=[p for p in sorted(suite.glob(pattern)) if (p/'metrics.json').exists()]
        for arm in ARMS:
            for count,chosen in [(1,runs[:1]),(3,runs[:3])]:
                if len(chosen)!=count:continue
                future=[];validation=[];historical=[]
                for root in chosen:
                    raw=np.load(root/(arm+'_future_raw_scaled.npy'),mmap_mode='r')
                    future.append(np.maximum(np.asarray(raw,dtype='float64'),0.))
                    suffix='val_endpoint.npy' if family=='LGB' else 'validation_trajectory.npy'
                    v=np.load(root/(arm+'_'+suffix),mmap_mode='r')
                    if v.ndim==3:v=v[:,-1]
                    validation.append(np.maximum(np.asarray(v,dtype='float64'),0.))
                    suffix='holdout_endpoint.npy' if family=='LGB' else 'historical_check_trajectory.npy'
                    v=np.load(root/(arm+'_'+suffix),mmap_mode='r')
                    if v.ndim==3:v=v[:,-1]
                    historical.append(np.maximum(np.asarray(v,dtype='float64'),0.))
                key=f'{family}_{arm}_n{count}'
                groups[key]=(np.mean(future,0),np.mean(validation,0),np.mean(historical,0),chosen)
    # A fixed, declared 50/50 cross-family candidate, not a leaderboard weight search.
    for n in [1,3]:
        a,b=f'LGB_profile_n{n}',f'GRU_profile_n{n}'
        if a in groups and b in groups:
            groups[f'profile_family_mean_n{n}']=tuple(.5*groups[a][i]+.5*groups[b][i] for i in range(3))+(groups[a][3]+groups[b][3],)
    for key,(future,val,hold,runs) in groups.items():
        filename=f'CarbonGlobe_{key}_CG52814_R2initial_nonnegative.csv'
        path=delivery/filename;record=delivery/(key+'_checks.json')
        if path.exists():
            item=read_json(record)
            if sha256(path)!=item['technical_checks']['sha256']:
                raise ValueError('Previously prepared candidate changed')
        else:
            checks=write_candidate(path,future,Path(cfg['test_dir'])/'sample_submission.csv')
            if checks['negative_count']!=[0,0]:raise ValueError('Negative final candidate value')
            with path.open(newline='',encoding='utf-8') as f:
                parsed=np.array([[float(r['height']),float(r['agb'])] for r in csv.DictReader(f)])
            np.testing.assert_array_equal(parsed,future)
            item={'key':key,'filename':filename,'technical_checks':checks,'csv_roundtrip_exact':True,
                'validation':metric(val,truth,np.tile(AGES,338)),
                'historical_check':metric(hold,held,np.tile(AGES,1000)),
                'future':{s:distribution(future[i*92565:(i+1)*92565]) for i,s in enumerate(['ssp126','ssp585'])},
                'source_runs':[str(p) for p in runs],'public_score':None,'uploaded':False}
            write_json(record,item)
        candidates.append(item)
    full=[]
    for p in sorted(suite.glob('*/metrics.json')):
        m=read_json(p)
        full.append({'run':p.parent.name,'seed':m.get('seed'),'window':m.get('window','history40'),
            'validation':{a:m['results'][a]['validation']['endpoint']['nonnegative']['score']
                if 'endpoint' in m['results'][a]['validation'] else m['results'][a]['validation']['nonnegative']['score'] for a in ARMS},
            'results':m['results']})
    result={'updated_at':now(),'suite':str(suite),'completed_runs':full,'candidates':candidates,
        'scope':{'train_sites':52814,'validation_sites':338,'historical_check_sites':1000},
        'reference_public_score':.128,'future_scores_unknown':True,'uploaded':False,
        'source_preservation':source_preserved(cfg,suite)}
    write_json(output/'完整实验结果.json',result)
    lines=['# 15个林龄初态信息：全量实验结果','',f"更新时间：{result['updated_at']}。",'',
        '训练站点52,814，全部15个林龄；338验证站点、1,000历史检查站点保留。control与profile使用相同已知初态，只有新增30项站点信息分别置零或实际提供。未来初态统一用R2七项还原。','',
        '四组首轮对照：LightGBM两组均预测40年变化量，GRU两组参数数量、初始权重、训练顺序和损失相同。没有利用未来真实答案。历史检查集此前已被查看，不称为新的独立盲测。','',
        '| 已完成模型 | 无站点信息：验证MSE | 有站点信息：验证MSE |','|---|---:|---:|']
    for r in full:
        lines.append(f"| {r['run']} | {r['validation']['control']:.8f} | {r['validation']['profile']:.8f} |")
    lines+=['','| 候选 | 验证MSE | 历史检查MSE | 公开榜 |','|---|---:|---:|---|']
    for c in candidates:
        lines.append(f"| {c['key']} | {c['validation']['score']:.8f} | {c['historical_check']['score']:.8f} | 待用户手动提交 |")
    lines+=['','单模型与同条件单模型比较；三次平均与已封存R2的公开榜0.128比较。表中本地分数不能换算成未来公开榜分数。跨时期检验若存在，使用只以前20年训练和拟合统计的模型评价后20年；不能用40年模型冒充这项检验。','',
        '每份CSV均185,130行、id,height,agb三列，编号与官方样例逐行一致。最终负值先逐模型置零，再做固定平均；无额外35米限幅，无二次缩放。原始数据和旧封存包保留；代理不进行上传或正式提交。','',
        '优先检验两类profile候选；control文件用于必要的比较，不要求把所有文件都提交。若有三次平均候选，使用对应n3文件。50/50跨模型候选权重事先固定，未按公开榜搜索。','',
        f'原始实验、训练断点和源代码快照：{suite}。','']
    text='\n'.join(lines)
    (output/'实验结果与候选说明.md').write_text(text,encoding='utf-8')
    (suite/'report.md').write_text(text,encoding='utf-8')
    (delivery/'候选说明.md').write_text(text,encoding='utf-8')
    if candidates and tag!='latest':
        bundle=output/(tag+'_候选.zip')
        if not bundle.exists():
            with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED) as z:
                for p in sorted(delivery.iterdir()):z.write(p,p.name)
            with zipfile.ZipFile(bundle) as z:
                if z.testzip() is not None:raise ValueError('Candidate ZIP corrupt')
    return result
