"""Sequential durable queue, status publication, sleep inhibition, local notices."""
from __future__ import annotations
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
sys.dont_write_bytecode = True
from v34_common import read_json, write_json, now, resources, sha256


def alive(pid):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    h = kernel.OpenProcess(0x1000, False, int(pid))
    if not h: return False
    try:
        code = wintypes.DWORD()
        kernel.GetExitCodeProcess(h, ctypes.byref(code))
        return code.value == 259
    finally: kernel.CloseHandle(h)


def main(suite):
    suite = Path(suite); cfg = read_json(suite/'config.json')
    lock = suite/'supervisor.lock'
    if lock.exists():
        pid = int(lock.read_text(encoding='ascii'))
        if alive(pid): raise RuntimeError('This queue is already running')
        lock.rename(suite/(f'stale_{pid}_{int(time.time())}.lockrecord'))
    with lock.open('x', encoding='ascii') as f: f.write(str(os.getpid()))
    state = read_json(suite/'queue_state.json') if (suite/'queue_state.json').exists() else {}
    state.update(status='running', supervisor_pid=os.getpid(), updated_at=now(), error=None,
                 main_training_jobs=7, uploaded=False, automatic_ablation=False)
    state.setdefault('started_at', now()); state.setdefault('jobs', [])
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    kernel.SetThreadExecutionState.restype = wintypes.DWORD
    state['sleep_inhibition_accepted'] = bool(kernel.SetThreadExecutionState(0x80000001))
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS=str(cfg['lgb_threads']), MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        CUDA_CACHE_PATH=str(suite/'runtime_cache'))
    py = Path(cfg['project'])/'.venv/Scripts/python.exe'
    logs = suite/'logs'; logs.mkdir(exist_ok=True)
    schedule = [('prepare', {}), ('preflight', {})]
    schedule += [('tree', {'seed': seed}) for seed in cfg['seeds']]
    schedule += [('neural', {'kind': 'gru', 'seed': seed}) for seed in cfg['seeds']]
    schedule += [('neural', {'kind': 'attention', 'seed': cfg['seeds'][0]}), ('finalize', {})]

    def publish():
        state['updated_at'] = now(); state['resources'] = resources()
        state['completed_models'] = len(list((suite/'models').glob('*/metrics.json')))
        write_json(suite/'queue_state.json', state)
        pointer = {'suite': str(suite), 'status': state['status'], 'phase': state.get('phase'),
            'supervisor_pid': os.getpid(), 'verified_at': state['updated_at'],
            'state': str(suite/'queue_state.json'), 'progress_md': str(suite/'训练进度.md'),
            'completed_models': state['completed_models'], 'total_models': 7}
        if state.get('archive'): pointer['archive'] = state['archive']
        write_json(cfg['task_pointer'], pointer)
        p = read_json(suite/'worker_progress.json') if (suite/'worker_progress.json').exists() else {}
        lines = ['# V3.4完整注意力与AGB路线进度', '', '更新时间：'+state['updated_at'], '',
            '状态：'+state['status']+'；阶段：'+str(state.get('phase')), '',
            f"新模型完成：{state['completed_models']}/7（三个AGB树模型、三个GRU、一个完整时序注意力模型）。", '',
            '正式训练覆盖52,814站点、15林龄、完整40年。神经网络每个完整轮次792,210条轨迹；不自动做消融或提交Kaggle。', '',
            '| 工作 | 状态 |', '|---|---|']
        for entry in state['jobs']: lines.append(f"| {entry['label']} | {entry['status']} |")
        if p:
            lines += ['', '当前工作：'+p['job']+' / '+p['stage']]
            for k, label in [('epoch', '当前轮次'), ('iteration', '树轮次'), ('sites_seen', '本轮已完成站点'),
                ('trajectories_seen', '本轮已完成轨迹'), ('validation_score', '最近验证误差'),
                ('estimated_training_epoch_seconds', '本轮纯训练估计秒数'), ('cuda_peak_GiB', 'PyTorch显存峰值GiB')]:
                if k in p: lines += [f'{label}：{p[k]}']
        if state.get('error'): lines += ['', '异常：', '```', state['error'], '```']
        lines += ['', '原数据和0.085封存版本保留。神经网络保存轮内断点；未完成的单个树模型重训。',
            '预测新公开分数和世界名次仍未知；本地指标不换算公开榜。', '']
        temporary = suite/'训练进度.md.tmp'; temporary.write_text('\n'.join(lines), encoding='utf-8')
        from v34_common import replace_retry
        replace_retry(temporary, suite/'训练进度.md')

    def notify(text):
        (suite/'完成通知.txt').write_text(now()+'\n'+text+'\n', encoding='utf-8')
        helper = suite/'completion_notice.py'
        helper.write_text('import ctypes,sys\nctypes.windll.user32.MessageBoxW(None,sys.argv[1],"CarbonGlobe V3.4",0x40)\n', encoding='utf-8')
        subprocess.Popen([str(py.with_name('pythonw.exe')), '-B', str(helper), text], creationflags=subprocess.CREATE_NO_WINDOW)

    try:
        for operation, options in schedule:
            label = operation+''.join('_'+str(v) for v in options.values())
            marker = (suite/'preparation_checks.json' if operation == 'prepare' else
                      suite/'preflight_checks.json' if operation == 'preflight' else
                      suite/'archive_record.json' if operation == 'finalize' else
                      suite/'models'/((options.get('kind', 'tree'))+'_'+str(options['seed']))/'metrics.json')
            if marker.exists():
                # Worker-level identities and completion are independently checked at finalization.
                if not any(j['label'] == label and j['status'] == 'complete' for j in state['jobs']):
                    state['jobs'].append({'label': label, 'status': 'complete', 'reused_completed_marker': True})
                continue
            state['phase'] = label
            entry = {'label': label, 'status': 'running', 'started_at': now()}; state['jobs'].append(entry)
            command = [str(py), '-B', str(suite/'source/v34_worker.py'), '--suite', str(suite), '--operation', operation]
            for key, value in options.items(): command += ['--'+key, str(value)]
            with (logs/(label+'.stdout.log')).open('a', encoding='utf-8') as out, (logs/(label+'.stderr.log')).open('a', encoding='utf-8') as err:
                child = subprocess.Popen(command, cwd=cfg['project'], env=env, stdout=out, stderr=err,
                                         creationflags=subprocess.CREATE_NO_WINDOW)
                entry['pid'] = child.pid; publish()
                while child.poll() is None:
                    time.sleep(5); publish()
                entry['exit_code'] = child.returncode
                entry['finished_at'] = now()
                if child.returncode != 0:
                    entry['status'] = 'failed'
                    tail = (logs/(label+'.stderr.log')).read_text(encoding='utf-8')[-6000:]
                    raise RuntimeError(label+' failed\n'+tail)
                if not marker.exists(): raise RuntimeError(label+' exited without completion marker')
                entry['status'] = 'complete'; publish()
        state['status'] = 'complete'; state['phase'] = 'complete'; state['finished_at'] = now()
        state['archive'] = read_json(suite/'archive_record.json')['archive']; publish()
        notify('七个全量模型及候选文件检查、封存已完成。请查看完整训练报告；未自动提交Kaggle。')
    except BaseException:
        state['status'] = 'failed'; state['error'] = traceback.format_exc(); publish()
        notify('V3.4队列出现异常，已保存日志及可用断点，请检查训练进度。')
        raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        if lock.exists() and lock.read_text(encoding='ascii') == str(os.getpid()): lock.unlink()


if __name__ == '__main__': main(sys.argv[1])
