"""Durable sequential four-model queue. No upload and no ablation figures."""
from pathlib import Path
import argparse
import ctypes
from ctypes import wintypes
import os
import subprocess
import sys
import time
import traceback
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/resilient_v2'))
from io_support import read_json, write_json, replace_retry
from datetime import datetime, timezone, timedelta


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def main(suite):
    suite = Path(suite)
    cfg = read_json(suite/'config.json')
    py = Path(cfg['project'])/'.venv/Scripts/python.exe'
    entry = ROOT/'scripts/run_v31.py'
    statefile = suite/'queue_state.json'
    lock = suite/'supervisor.lock'
    if lock.exists():
        raise RuntimeError('Existing supervisor lock; verify previous process before resuming.')
    lock.write_text(str(os.getpid()), encoding='ascii')
    prior = read_json(statefile) if statefile.exists() else {}
    state = {'started_at': prior.get('started_at', now()), 'updated_at': now(),
             'status': 'running', 'supervisor_pid': os.getpid(), 'suite': str(suite),
             'jobs': prior.get('jobs', []), 'execute_all_four': True,
             'ablation_figures': False, 'uploaded': False, 'phase': 'starting'}
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    kernel.SetThreadExecutionState.restype = wintypes.DWORD
    state['sleep_prevention_accepted'] = bool(kernel.SetThreadExecutionState(0x80000001))

    def publish():
        state['updated_at'] = now()
        write_json(statefile, state)
        current = suite/(state['phase']+'_progress.json')
        progress = read_json(current) if current.exists() else {}
        lines = ['# V3.1四个全量模型训练进度', '', f"更新时间：{state['updated_at']}。", '',
            f"队列状态：{state['status']}；当前阶段：{state['phase']}。", '',
            '每个模型均使用52,814个训练站点、15个初始林龄，每轮完整主任务792,210条，另有等量辅助任务。', '',
            '按用户授权，四个模型全部执行，20年比较门槛只用于记录，不阻止40年训练。本轮不补消融图，不自动提交。', '',
            '| 阶段 | 模型 | 状态 |', '|---|---|---|']
        for phase, label in [('early20', '20年'), ('history40', '40年')]:
            metrics = suite/phase/'metrics.json'
            if metrics.exists():
                status = '完成'
            elif state['phase'] == phase and state['status'] == 'running':
                status = '训练或最终评估中'
            elif state['phase'] == phase and state['status'] == 'failed':
                status = '异常，保留断点'
            else:
                status = '等待'
            for arm in ['固定起点', '变化起点']:
                lines.append(f'| {label} | {arm} | {status} |')
        if progress:
            lines += ['', f"最近训练状态：{progress.get('stage', '')}。"]
            if 'epoch' in progress:
                lines += [f"当前第{progress['epoch']}轮；已处理{progress.get('seen', 0):,}/792,210条主任务。"]
            if progress.get('estimated_epoch_seconds'):
                lines += [f"本轮处理速度估算：{progress['estimated_epoch_seconds']/60:.1f}分钟/轮（两模型合计，含主辅任务，验证另计）。"]
            if progress.get('best'):
                lines += ['最佳验证记录：'+str(progress['best'])]
        if state.get('error'):
            lines += ['', '异常记录：', '```', state['error'], '```']
        lines += ['', '日志和断点保存在各阶段目录；原0.088版本保留。训练管理程序防止自动睡眠，完成或失败后恢复。完成或异常会弹窗提醒。', '']
        temporary = suite/'训练进度.md.tmp'
        temporary.write_text('\n'.join(lines), encoding='utf-8')
        replace_retry(temporary, suite/'训练进度.md')

    def notify(message):
        helper = suite/'completion_notice.py'
        helper.write_text('import ctypes,sys\nctypes.windll.user32.MessageBoxW(None,sys.argv[1],"CarbonGlobe V3.1",0x40)\n', encoding='utf-8')
        subprocess.Popen([str(Path(cfg['project'])/'.venv/Scripts/pythonw.exe'), '-B', str(helper), message],
                         creationflags=subprocess.CREATE_NO_WINDOW)

    try:
        publish()
        for stage in ['checks', 'early20', 'history40', 'report']:
            marker = (suite/'checks_complete.json' if stage == 'checks' else
                      suite/'完整实验结果.json' if stage == 'report' else suite/stage/'metrics.json')
            if marker.exists():
                continue
            state['phase'] = stage
            with (suite/(stage+'_console.log')).open('ab') as stream:
                child = subprocess.Popen([str(py), '-B', '-X', 'utf8', str(entry), stage, '--suite', str(suite)],
                    cwd=str(suite), stdout=stream, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW)
            job = {'stage': stage, 'pid': child.pid, 'started_at': now(), 'status': 'running'}
            state['jobs'].append(job)
            publish()
            last = time.monotonic()
            while child.poll() is None:
                if time.monotonic()-last >= 25:
                    publish()
                    last = time.monotonic()
                time.sleep(3)
            job.update(finished_at=now(), exit_code=child.returncode,
                       status='complete' if child.returncode == 0 else 'failed')
            if child.returncode != 0 or not marker.exists():
                raise RuntimeError(f'{stage} failed; inspect {stage}_console.log. Checkpoints preserved.')
            publish()
        state.update(status='complete', phase='complete', finished_at=now())
        publish()
        notify('四个全量GRU已完成，结果、权重和两份检查通过的候选文件已保存。本轮没有制作消融图，也没有自动提交。')
    except Exception:
        state.update(status='failed', error=traceback.format_exc())
        publish()
        notify('V3.1任务出现异常，日志和现有断点已保留，请查看训练进度。')
        raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', type=Path, required=True)
    main(parser.parse_args().suite)
