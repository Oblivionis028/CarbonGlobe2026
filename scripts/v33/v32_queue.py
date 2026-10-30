"""Unattended V3.2 queue, atomic progress, fit-boundary restart and final notice."""
from __future__ import annotations
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic(path, value, as_json=True):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) if as_json else value
    temp.write_text(text, encoding='utf-8')
    for i in range(12):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if i == 11:
                raise
            time.sleep(.15)


def alive(pid):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if handle:
        kernel.CloseHandle(handle)
        return True
    return ctypes.get_last_error() == 5


def main(suite):
    suite = Path(suite).resolve()
    cfg = read(suite/'config.json')
    py = Path(cfg['project'])/'.venv/Scripts/python.exe'
    worker = Path(__file__).with_name('v32_worker.py')
    lock = suite/'supervisor.lock'
    if lock.exists():
        previous = int(lock.read_text(encoding='ascii'))
        if alive(previous):
            raise RuntimeError(f'V3.2 supervisor already running with PID {previous}')
        # Keep evidence of interrupted orchestration; completed fit files are verified on reuse.
        lock.rename(suite/f'supervisor_stale_{previous}_{int(time.time())}.lockrecord')
    with lock.open('x', encoding='ascii') as stream:
        stream.write(str(os.getpid()))
    prior = read(suite/'queue_state.json') if (suite/'queue_state.json').exists() else {}
    state = {'started_at': prior.get('started_at', now()), 'updated_at': now(), 'status': 'running',
        'supervisor_pid': os.getpid(), 'phase': 'starting', 'jobs': prior.get('jobs', []),
        'scope': '52814 sites x 15 ages x full40 years', 'core_regressors': 34,
        'run_all_three_core_schemes': True, 'conditional_replication': True,
        'uploaded': False, 'ablation_figures': False}
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    kernel.SetThreadExecutionState.restype = wintypes.DWORD
    state['sleep_prevention_accepted'] = bool(kernel.SetThreadExecutionState(0x80000001))
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def publish():
        state['updated_at'] = now()
        markers = list((suite/'models').glob('*/*_fit.json'))
        state['completed_regressors'] = len(markers)
        atomic(suite/'queue_state.json', state)
        current = read(suite/'worker_progress.json') if (suite/'worker_progress.json').exists() else {}
        lines = ['# V3.2全量任务进度', '', f"更新时间：{state['updated_at']}。", '',
            f"任务状态：{state['status']}；当前阶段：{state['phase']}。", '',
            f"已完成回归器：{len(markers)}；核心任务共34个。达到既定门槛后自动追加两个随机种子。", '',
            '全量范围：52,814个训练站点、15种林龄、完整40年。验证338站点和历史检查1,000站点不参与训练。', '',
            '| 方案 | 已完成回归器 | 核心需要 |', '|---|---:|---:|']
        for scheme, count in [('F1', 2), ('F2', 2), ('F3', 30)]:
            done = len(list((suite/'models'/f'{scheme}_seed20261026').glob('*_fit.json')))
            lines.append(f'| {scheme} | {done} | {count} |')
        if current:
            lines += ['', f"最近工作：{current.get('phase')} / {current.get('stage')}。"]
            if 'iteration' in current:
                lines += [f"当前回归器第{current['iteration']}轮；验证变化量MSE={current['validation_delta_MSE']:.8f}。"]
            if current.get('resources'):
                r = current['resources']
                lines += [f"当前进程内存{r['working_set_GiB']:.2f}GB；系统可用内存{r['free_system_memory_GiB']:.2f}GB。"]
        records = []
        for marker in markers:
            try:
                item = read(marker)
                if item['scheme'] in ['F1', 'F2']:
                    records.append(item['seconds'])
            except (OSError, ValueError):
                pass
        if records:
            lines += ['', f"已完成共享回归器平均耗时：{sum(records)/len(records)/60:.1f}分钟。分林龄回归器的数据规模不同，不按同一速度直接相乘。"]
        if state.get('error'):
            lines += ['', '异常记录：', '```', state['error'], '```']
        lines += ['', '每个模型完成后保存权重、预测与校验；中断后复用核验通过的完整回归器，未完成的单个回归器从头重训。', '',
            '主要使用CPU四线程，按块读取；GPU空闲正常。运行中防止自动睡眠，允许屏幕关闭；任务结束后恢复。请保持电脑开机供电。', '',
            '原数据和0.088封存版本保留；不自动提交Kaggle、不推送GitHub、不制作消融图。', '']
        atomic(suite/'训练进度.md', '\n'.join(lines), False)

    def notice(message):
        (suite/'完成通知.txt').write_text(now()+'\n'+message+'\n', encoding='utf-8')
        helper = suite/'completion_notice.py'
        helper.write_text('import ctypes,sys\nctypes.windll.user32.MessageBoxW(None,sys.argv[1],"CarbonGlobe V3.2",0x40)\n', encoding='utf-8')
        try:
            subprocess.Popen([str(py.with_name('pythonw.exe')), '-B', str(helper), message],
                             creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError as exc:
            state['notification_error_type'] = type(exc).__name__

    def run(operation, **options):
        label = operation
        if operation == 'fit':
            label += '_'+options['scheme']+'_'+str(options['seed'])+'_'+str(options.get('age_index', -1))+'_'+str(options['target_index'])
        command = [str(py), '-B', str(worker), '--suite', str(suite), '--operation', operation]
        for key, value in options.items():
            command.extend(['--'+key.replace('_', '-'), str(value)])
        state['phase'] = label
        for attempt in range(1, 3):
            log = suite/'logs'/(label+f'_attempt{attempt}.log')
            log.parent.mkdir(exist_ok=True)
            with log.open('a', encoding='utf-8') as stream:
                child = subprocess.Popen(command, cwd=suite, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW)
                job = {'operation': operation, 'options': options, 'pid': child.pid,
                       'started_at': now(), 'status': 'running', 'attempt': attempt, 'log': str(log)}
                state['jobs'].append(job)
                publish()
                last = time.monotonic()
                while child.poll() is None:
                    if time.monotonic()-last > 25:
                        publish()
                        last = time.monotonic()
                    time.sleep(2)
                job.update(finished_at=now(), exit_code=child.returncode,
                           status='complete' if child.returncode == 0 else 'failed')
                publish()
            if child.returncode == 0:
                return
            # Only a model fit is retried automatically; semantic/preparation failures stop.
            if operation != 'fit' or attempt == 2:
                raise RuntimeError(f'{label} failed with exit code {child.returncode}; inspect {log}')
        raise RuntimeError('Unexpected retry state')

    def fit_scheme(scheme, seed):
        for age in (range(15) if scheme == 'F3' else [-1]):
            for target in range(2):
                run('fit', scheme=scheme, seed=seed, age_index=age, target_index=target)

    try:
        publish()
        if not (suite/'preparation_checks.json').exists():
            run('prepare')
        run('baseline')
        for scheme in ['F1', 'F2', 'F3']:
            fit_scheme(scheme, 20261026)
        run('core_evaluate')
        selected = read(suite/'core_results.json')['replication_selected']
        state['replication_selected'] = selected
        publish()
        if selected:
            for seed in [20261027, 20261028]:
                fit_scheme(selected, seed)
        run('finalize')
        run('archive')
        state.update(status='complete', phase='complete', finished_at=now(),
                     archive=read(suite/'archive_record.json')['archive'])
        publish()
        notice('V3.2三个全量方案与规定的条件性重复已处理完成。权重、报告、候选CSV和校验记录已保存并封存。未自动提交Kaggle。')
    except Exception:
        state.update(status='failed', error=traceback.format_exc(), failed_at=now())
        publish()
        notice('V3.2任务出现异常，已保存日志和完成的模型，请查看训练进度。未自动提交。')
        raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', type=Path, required=True)
    main(parser.parse_args().suite)
