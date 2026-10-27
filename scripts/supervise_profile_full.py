"""Monitor the authorized full-site queue, publish results, and keep Windows awake."""
from __future__ import annotations
import ctypes
from ctypes import wintypes
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time
import traceback

CHAT=Path('D:\\Codex program\\2026-10-24\\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
sys.path.insert(0,str(PROJECT/'scripts/resilient_v2'))
from io_support import read_json,write_json,replace_retry
OUTPUT=CHAT/'outputs/15林龄全量实验_20261028'
START=read_json(OUTPUT/'任务定位.json')
SUITE=Path(START['suite'])
CFG=read_json(SUITE/'config.json')
PYTHON=PROJECT/'.venv/Scripts/python.exe'
ENTRY=SUITE/'source_snapshot/scripts/run_profile_full.py'
K=ctypes.WinDLL('kernel32',use_last_error=True)
K.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];K.OpenProcess.restype=wintypes.HANDLE
K.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
K.CloseHandle.argtypes=[wintypes.HANDLE]
K.SetThreadExecutionState.argtypes=[wintypes.DWORD]
K.SetThreadExecutionState.restype=wintypes.DWORD


def now():return datetime.now().astimezone().isoformat(timespec='seconds')


def alive(pid):
    handle=K.OpenProcess(0x1000,False,pid)
    if not handle:return False
    try:
        code=wintypes.DWORD()
        return bool(K.GetExitCodeProcess(handle,ctypes.byref(code))) and code.value==259
    finally:K.CloseHandle(handle)


def launch(step,seed=None,window='history40',entry=None):
    name=step+'_'+window+'_seed'+str(seed)
    active_entry=entry or (SUITE/'source_snapshot/scripts/run_profile_early_lgb.py' if step=='early_lgb' else
                          SUITE/'source_snapshot/scripts/run_profile_early_gru.py' if step=='gru' and window=='early20' else ENTRY)
    args=[str(PYTHON),'-B','-X','utf8',str(active_entry),step,'--suite',str(SUITE)]
    if seed is not None:args+=['--seed',str(seed)]
    if step=='gru':args+=['--window',window]
    log=SUITE/(name+'_console.log')
    with log.open('ab') as stream:
        child=subprocess.Popen(args,cwd=str(PROJECT),stdout=stream,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW|subprocess.ABOVE_NORMAL_PRIORITY_CLASS)
    return {'step':step,'seed':seed,'window':window,'pid':child.pid,'started_at':now(),'console':str(log),'status':'running'}


def result_path(job):
    if job['step']=='lgb':return SUITE/('lgb_seed'+str(job['seed']))/'metrics.json'
    if job['step']=='early_lgb':return SUITE/('lgb_early20_seed'+str(job['seed']))/'metrics.json'
    return SUITE/('gru_'+job['window']+'_seed'+str(job['seed']))/'metrics.json'


def gain(job):
    r=read_json(result_path(job))['results']
    def score(arm):
        v=r[arm]['validation']
        if 'endpoint' in v:v=v['endpoint']
        return v['nonnegative']['score']
    return (score('control')-score('profile'))/score('control')


def notify(message):
    # A separate GUI process cannot block checkpointing or final state publication.
    p=SUITE/'completion_notice.py'
    if not p.exists():
        p.write_text('import ctypes,sys\nctypes.windll.user32.MessageBoxW(None,sys.argv[1],"CarbonGlobe 全量实验",0x40|0x40000)\n',encoding='utf-8')
    subprocess.Popen([str(PROJECT/'.venv/Scripts/pythonw.exe'),'-B',str(p),message],creationflags=subprocess.CREATE_NO_WINDOW)


def publish(state):
    state['updated_at']=now()
    write_json(OUTPUT/'任务状态.json',state)
    write_json(SUITE/'queue_state.json',state)
    lines=['# 15林龄全量实验进度','',f"更新时间：{state['updated_at']}。",'',
        '全部训练站点52,814，每轮792,210条轨迹；没有减少数据。首轮四组对照后，依据338站点验证是否改善决定额外重复和跨时期复核。','',
        f"队列状态：{state['status']}；管理进程：{state['supervisor_pid']}。",'']
    for j in state['jobs']:
        line=f"- {j['step']}，{j['window']}，随机起点{j['seed']}：{j['status']}"
        if j['status']=='running':
            progress=SUITE/(('lgb' if j['step']=='lgb' else 'early_lgb' if j['step']=='early_lgb' else 'gru_'+j['window']+'_seed'+str(j['seed']))+'_progress.json')
            if progress.exists():
                d=read_json(progress)
                line+='；'+str(d.get('stage',''))
                if 'epoch' in d:line+=f"，第{d['epoch']}轮，{d.get('seen',0):,}/792,210条"
                if 'iteration' in d:line+=f"，{d.get('arm')} {d.get('target')} 第{d['iteration']}轮"
                if d.get('best'):line+='；最佳验证 '+str(d['best'])
        lines.append(line)
    if state.get('conditional_decisions'):
        lines+=['','条件性安排：']+[f'- {k}：{v}' for k,v in state['conditional_decisions'].items()]
    lines+=['','首轮完成会先生成结果和候选，再继续追加实验。代理不上传或正式提交Kaggle。屏幕可以熄灭；管理程序运行时防止系统自动睡眠，完成后恢复。','']
    temporary=OUTPUT/('训练进度.'+str(state['supervisor_pid'])+'.tmp')
    temporary.write_text('\n'.join(lines),encoding='utf-8')
    replace_retry(temporary,OUTPUT/'训练进度.md')


def make_report(tag):
    args=[str(PYTHON),'-B','-X','utf8','-c',
        'import sys;from pathlib import Path;root=Path(sys.argv[1]);sys.path.insert(0,str(root/"src"));sys.path.insert(0,str(root/"scripts/resilient_v2"));from io_support import read_json;from carbonglobe.profile_report import report;report(read_json(Path(sys.argv[2])/"config.json"),Path(sys.argv[2]),sys.argv[3])',
        str(SUITE/'source_snapshot'),str(SUITE),tag]
    with (SUITE/'report_console.log').open('ab') as stream:
        subprocess.run(args,cwd=str(PROJECT),stdout=stream,stderr=subprocess.STDOUT,check=True,creationflags=subprocess.CREATE_NO_WINDOW)


def archive_results():
    import shutil
    import hashlib
    def sha(path):
        h=hashlib.sha256()
        with Path(path).open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
        return h.hexdigest()
    destination=PROJECT/'artifacts/releases'/(SUITE.name+'_archive')
    if destination.exists():raise FileExistsError('Existing result archive preserved')
    destination.mkdir()
    for p in sorted(SUITE.rglob('*')):
        if not p.is_file():continue
        relative=p.relative_to(SUITE)
        if 'early20_tree_cache' in relative.parts or p.name in ['last.pt','queue_state.json'] or p.name.endswith('_progress.json'):continue
        if p.suffix not in ['.py','.json','.md','.txt','.npz','.npy','.pt']:continue
        target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    shutil.copytree(OUTPUT/'提交候选',destination/'candidates')
    for name in ['完整实验结果.json','实验结果与候选说明.md']:
        shutil.copy2(OUTPUT/name,destination/name)
    files={p.relative_to(destination).as_posix():sha(p) for p in sorted(destination.rglob('*')) if p.is_file()}
    write_json(destination/'manifest.json',{'created_at':now(),'files':files,
        'excluded':'large derived early20 feature cache, last checkpoints and mutable progress; original sources referenced only'})
    for name,digest in files.items():
        if sha(destination/name)!=digest:raise ValueError('Final local archive differs')
    record={'finished_at':now(),'archive':str(destination),'archive_files_verified':len(files),
        'manifest_sha256':sha(destination/'manifest.json'),'uploaded':False}
    write_json(OUTPUT/'版本封存记录.json',record)
    return record


def main():
    lock=SUITE/'supervisor.lock'
    if lock.exists():raise RuntimeError('Supervisor lock exists; check live process first')
    lock.write_text(str(__import__('os').getpid()),encoding='ascii')
    prior=read_json(SUITE/'queue_state.json') if (SUITE/'queue_state.json').exists() else {}
    if prior.get('status')=='complete':
        lock.unlink(missing_ok=True)
        print('Queue already complete; existing model archive preserved.')
        return
    state={'started_at':prior.get('started_at',now()),'supervisor_pid':__import__('os').getpid(),'suite':str(SUITE),'status':'running',
        'jobs':[],'conditional_decisions':{},'uploaded':False,'core_deadline':CFG['core_deadline_Asia_Shanghai']}
    if prior.get('jobs'):
        state['jobs']=prior['jobs']
        for key in ['first_round_report_at','deadline_report_at']:
            if key in prior:state[key]=prior[key]
    else:
        for j in START['processes']:
            if j['step'] in ['lgb','gru']:
                state['jobs'].append({**j,'seed':j.get('seed',CFG['seed']),'window':j.get('window','history40'),'status':'running'})
    planned={'lgb':[],'gru':[]}
    decided=set();first_report='first_round_report_at' in state;last_publish=0.
    state['sleep_prevention_api_accepted']=bool(K.SetThreadExecutionState(0x80000001))
    try:
        while True:
            changed=False
            for job in state['jobs']:
                if job['status']!='running':continue
                if result_path(job).exists():job['status']='complete';job['finished_at']=now();changed=True
                elif not alive(job['pid']):
                    job['status']='failed';job['finished_at']=now();state['status']='failed'
                    publish(state);notify('全量实验出现异常，已保留日志和现有断点，请查看任务状态。')
                    return
            if (SUITE/'STOP_SCHEDULING.flag').exists():
                state['status']='stopped_scheduling';publish(state);return
            for family in ['lgb','gru']:
                initial=next(j for j in state['jobs'] if j['step']==family and j['seed']==CFG['seed'] and j['window']=='history40')
                if initial['status']=='complete' and family not in decided:
                    relative=gain(initial);decided.add(family)
                    if relative>=CFG['repeat_min_relative_validation_gain']:
                        planned[family]=[(family,s,'history40') for s in CFG['repeat_seeds']]
                        if family=='gru':planned[family].insert(0,('gru',CFG['seed'],'early20'))
                        if family=='lgb':planned[family].append(('early_lgb',CFG['seed'],'early20'))
                        existing={(j['step'],j['seed'],j['window']) for j in state['jobs']}
                        planned[family]=[j for j in planned[family] if j not in existing]
                        state['conditional_decisions'][family]=f'首轮验证改善{relative:.2%}，安排两个额外起点及前20年训练、后20年复核'
                    else:
                        state['conditional_decisions'][family]=f'首轮验证改善{relative:.2%}，未达预先声明的0.5%，停止该方向额外重复，保留首轮候选'
                    changed=True
            for family in ['lgb','gru']:
                active=any(j['status']=='running' and (j['step'] in ['lgb','early_lgb'] if family=='lgb' else j['step']=='gru') for j in state['jobs'])
                if not active and planned[family]:
                    step,seed,window=planned[family].pop(0)
                    state['jobs'].append(launch(step,seed,window));changed=True
            initial=[j for j in state['jobs'] if j['seed']==CFG['seed'] and j['window']=='history40' and j['step'] in ['lgb','gru']]
            if not first_report and len(initial)==2 and all(j['status']=='complete' for j in initial):
                make_report('首轮');first_report=True;state['first_round_report_at']=now();changed=True
                notify('首轮四组全量对照已完成，已生成检查通过的候选和结果。后续条件性实验会继续，请查看MD进度。')
            if datetime.now().astimezone()>=datetime.fromisoformat(CFG['core_deadline_Asia_Shanghai']) and 'deadline_report_at' not in state:
                make_report('六点阶段');state['deadline_report_at']=now();changed=True
                notify('早上6点的阶段结果已保存。若队列仍在运行，追加实验会继续；请查看MD进度中的已完成和剩余项目。')
            if len(decided)==2 and not any(j['status']=='running' for j in state['jobs']) and not any(planned.values()):
                make_report('最终')
                state['status']='archiving';publish(state)
                state['archive']=archive_results()
                state['status']='complete';state['finished_at']=now();publish(state)
                notify('本轮15林龄全量实验队列已完成，模型、完整预测、候选CSV和MD报告已保存。请查看实验结果。')
                return
            if changed or time.perf_counter()-last_publish>=30:
                publish(state);last_publish=time.perf_counter()
            time.sleep(5)
    except Exception:
        state['status']='failed';state['error']=traceback.format_exc()
        (SUITE/'supervisor_error.txt').write_text(state['error'],encoding='utf-8')
        publish(state);notify('实验管理程序出现异常，训练断点和日志仍保留，请检查。')
        raise
    finally:
        K.SetThreadExecutionState(0x80000000)
        lock.unlink(missing_ok=True)


if __name__=='__main__':main()
