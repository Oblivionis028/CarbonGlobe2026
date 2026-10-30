"""Durable full V3.3 queue including one age-attention model."""
from __future__ import annotations
import argparse
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
sys.dont_write_bytecode = True
from v32_queue import now, read, atomic, alive


def main(suite):
    suite = Path(suite).resolve()
    cfg = read(suite/'config.json')
    py = Path(cfg['project'])/'.venv/Scripts/python.exe'
    worker = Path(__file__).with_name('v33_worker.py')
    lock = suite/'supervisor.lock'
    if lock.exists():
        old = int(lock.read_text(encoding='ascii'))
        if alive(old):
            raise RuntimeError('V3.3 supervisor already active')
        lock.rename(suite/f'supervisor_stale_{old}_{int(time.time())}.lockrecord')
    with lock.open('x', encoding='ascii') as stream:
        stream.write(str(os.getpid()))
    prior = read(suite/'queue_state.json') if (suite/'queue_state.json').exists() else {}
    state = {'started_at': prior.get('started_at', now()), 'updated_at': now(), 'status': 'running',
        'supervisor_pid': os.getpid(), 'phase': 'starting', 'jobs': prior.get('jobs', []),
        'execute_all_five_stages': True, 'attention_model_required': True,
        'tree_repeats_conditional': True, 'uploaded': False, 'ablation_figures': False}
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS='4', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    kernel.SetThreadExecutionState.restype = wintypes.DWORD
    state['sleep_prevention_accepted'] = bool(kernel.SetThreadExecutionState(0x80000001))

    def publish():
        state['updated_at'] = now()
        state['new_tree_regressors_completed'] = len(list((suite/'models').glob('*/*_fit.json')))
        atomic(suite/'queue_state.json', state)
        pointer = {'suite': str(suite), 'entry': str(Path(__file__)), 'status': state['status'],
            'verified_at': state['updated_at'], 'live_status_file': str(suite/'queue_state.json'),
            'progress_md': str(suite/'训练进度.md'), 'supervisor_pid': os.getpid(),
            'stage': state['phase'], 'run_id': cfg['run_id']}
        if state.get('archive'):
            pointer['archive'] = state['archive']
        atomic(cfg['task_pointer'], pointer)
        current = read(suite/'worker_progress.json') if (suite/'worker_progress.json').exists() else {}
        flags = [('初始F2树高＋旧AGB核验', suite/'initial_hybrid_checks.json'),
                 ('30项加林龄参考及选择', suite/'tree_selection.json'),
                 ('重复与树模型候选', suite/'tree_final.json'),
                 ('全量林龄注意力网络', suite/'neural/metrics.json'),
                 ('结果汇总与封存', suite/'archive_record.json')]
        lines = ['# V3.3全量执行进度', '', f"更新时间：{state['updated_at']}。", '',
            f"状态：{state['status']}；当前阶段：{state['phase']}。", '',
            '每个新树回归器使用52,814站点×15林龄＝792,210条训练轨迹。注意力网络每轮覆盖全部52,814站点与15林龄，使用完整40年气候摘要。', '',
            '| 阶段 | 状态 |', '|---|---|']
        lines += [f"| {label} | {'完成' if marker.exists() else '待完成'} |" for label, marker in flags]
        lines += ['', f"已完成新的树回归器：{state['new_tree_regressors_completed']}；原权重复用不计新训练。"]
        if current:
            lines += ['', f"最近工作：{current.get('phase')} / {current.get('stage')}。"]
            for key, label in [('iteration', '回归器轮次'), ('epoch', '网络轮次'), ('sites_seen', '本轮已完成站点')]:
                if key in current:
                    lines += [f"{label}：{current[key]}。"]
            if 'estimated_epoch_seconds' in current:
                lines += [f"当前完整网络轮次估时：{current['estimated_epoch_seconds']:.1f}秒（验证另计）。"]
            if 'resources' in current:
                r = current['resources']
                lines += [f"进程内存{r['working_set_GiB']:.2f}GB；系统可用内存{r['free_system_memory_GiB']:.2f}GB。"]
            if 'cuda_peak_GiB' in current:
                lines += [f"网络阶段PyTorch显存峰值：{current['cuda_peak_GiB']:.2f}GB。"]
        if state.get('error'):
            lines += ['', '异常记录：', '```', state['error'], '```']
        lines += ['', '树模型按完整回归器恢复；网络保存训练断点。原数据、旧模型保留，不自动上传或提交，不推送GitHub，不制作消融图。运行时防止自动睡眠，完成或异常会本机弹窗。', '']
        atomic(suite/'训练进度.md', '\n'.join(lines), False)

    def notice(text):
        (suite/'完成通知.txt').write_text(now()+'\n'+text+'\n', encoding='utf-8')
        helper = suite/'completion_notice.py'
        helper.write_text('import ctypes,sys\nctypes.windll.user32.MessageBoxW(None,sys.argv[1],"CarbonGlobe V3.3",0x40)\n', encoding='utf-8')
        subprocess.Popen([str(py.with_name('pythonw.exe')), '-B', str(helper), text], creationflags=subprocess.CREATE_NO_WINDOW)

    def run(operation, neural=False, **options):
        label = operation+('_'+str(options) if options else '')
        label = label.replace(' ', '').replace("'", '').replace('{', '').replace('}', '').replace(':', '-').replace(',', '_')
        entry = suite/'neural_source/v33_neural.py' if neural else worker
        command = [str(py), '-B', str(entry), '--suite', str(suite), '--operation', operation]
        for key, value in options.items():
            command += ['--'+key.replace('_', '-'), str(value)]
        state['phase'] = label
        for attempt in range(1, 3):
            log = suite/'logs'/(label+f'_attempt{attempt}.log')
            log.parent.mkdir(exist_ok=True)
            with log.open('a', encoding='utf-8') as stream:
                child = subprocess.Popen(command, cwd=suite, env=env, stdout=stream, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW)
                job = {'operation': operation, 'neural_stage': neural, 'options': options,
                    'pid': child.pid, 'started_at': now(), 'status': 'running', 'attempt': attempt, 'log': str(log)}
                state['jobs'].append(job)
                publish()
                last = time.monotonic()
                while child.poll() is None:
                    if time.monotonic()-last >= 25:
                        publish(); last = time.monotonic()
                    time.sleep(2)
                job.update(status='complete' if child.returncode == 0 else 'failed',
                    exit_code=child.returncode, finished_at=now())
                publish()
            if child.returncode == 0:
                return
            if operation not in ['fit', 'train'] or attempt == 2:
                raise RuntimeError(f'{label} failed; see {log}')
        raise RuntimeError('Unexpected retry state')

    try:
        publish()
        if not (suite/'baseline_checks.json').exists():
            run('prepare')
        run('hybrid')
        for target in range(2):
            run('fit', scheme='F4', seed=20261026, target_index=target)
        run('select')
        selection = read(suite/'tree_selection.json')
        state['selected'] = selection['selected']
        state['repeat_seeds'] = selection['repeat_seeds']
        publish()
        for seed in selection['repeat_seeds']:
            for target, scheme in enumerate(selection['selected']):
                if scheme != 'F0':
                    run('fit', scheme=scheme, seed=seed, target_index=target)
        run('tree_final')
        state['phase'] = 'awaiting_registered_neural_stage'
        publish()
        tick = time.monotonic()
        while not (suite/'neural_stage_ready.json').exists():
            if time.monotonic()-tick > 7200:
                raise RuntimeError('Neural stage implementation not registered within2hours; tree results preserved')
            time.sleep(10)
            publish()
        run('check', neural=True)
        run('train', neural=True)
        run('archive')
        state.update(status='complete', phase='complete', finished_at=now(), archive=read(suite/'archive_record.json')['archive'])
        publish()
        notice('V3.3全部计划已完成：分目标对照、条件重复、候选检查及一个全量林龄注意力网络。结果和权重已封存，未自动提交Kaggle。')
    except Exception:
        state.update(status='failed', failed_at=now(), error=traceback.format_exc())
        publish()
        notice('V3.3任务出现异常，已保留完整模型、训练断点与日志，请查看训练进度。没有自动提交。')
        raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', required=True, type=Path)
    main(parser.parse_args().suite)
