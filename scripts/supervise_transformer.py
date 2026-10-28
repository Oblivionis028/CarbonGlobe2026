"""Hidden single-job supervisor: heartbeat, keep-awake, and completion notice."""
from pathlib import Path
import argparse
import ctypes
import os
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/resilient_v2'))
from io_support import read_json, write_json, replace_retry
from carbonglobe.core import now


def notice(message):
    code = 'import ctypes; ctypes.windll.user32.MessageBoxW(0, ' + repr(message) + ", 'CarbonGlobe V3训练通知', 0x40)"
    subprocess.Popen([sys.executable, '-B', '-X', 'utf8', '-c', code],
                     creationflags=subprocess.CREATE_NO_WINDOW, close_fds=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', required=True, type=Path)
    args = parser.parse_args()
    suite = args.suite.resolve()
    cfg = read_json(suite / 'config.json')
    output = Path(cfg['output'])
    check = read_json(suite / 'preflight.json')
    if not check['passed']:
        raise RuntimeError('Preflight did not pass')
    lock = suite / 'supervisor.lock'
    with lock.open('x', encoding='utf-8') as f:
        f.write(str(os.getpid()))
    name = f"transformer_history40_seed{cfg['seed']}"
    progress_path = suite / (name + '_progress.json')
    started = now()
    worker = None
    kernel = ctypes.windll.kernel32
    keep_awake = bool(kernel.SetThreadExecutionState(0x80000001))

    def publish(stage, returncode=None, error=None):
        progress = read_json(progress_path) if progress_path.exists() else {}
        training = read_json(output / '任务状态.json') if (output / '任务状态.json').exists() else {}
        record = {'updated_at': now(), 'started_at': started, 'stage': stage,
            'suite': str(suite), 'supervisor_pid': os.getpid(),
            'worker_launcher_pid': worker.pid if worker else None,
            'worker_pid': training.get('worker_pid'), 'worker_returncode': returncode,
            'keep_awake_requested': keep_awake, 'one_job_only': True,
            'automatic_repeats': False, 'progress': progress, 'error': error}
        write_json(output / '后台任务.json', record)
        lines = ['# V3全量训练进度', '', f'更新时间：{record["updated_at"]}；开始时间：{started}。', '',
            f'状态：{stage}。本次只运行首个随机起点的两组全量模型。', '',
            f'训练52,814站点、15林龄，每轮792,210条轨迹；批次{cfg["batch_size"]}，读取块{cfg["training_site_block"]}站点，预读下一块。', '']
        if progress:
            lines += [f'当前步骤：{progress.get("stage", "启动")}；轮次：{progress.get("epoch", "—")}；本轮已处理：{progress.get("seen", "—")}。', '']
            estimate = progress.get('estimated_epoch_training_seconds')
            if estimate:
                lines += [f'当前轮训练部分估计：{estimate / 60:.1f}分钟；验证和最终预测另计。', '']
            for arm, value in progress.get('best', {}).items():
                lines += [f'- {arm}最佳验证MSE：{value["score"]:.8f}，第{value["epoch"]}轮。']
        if error:
            lines += ['', '异常：', '', '```text', error, '```']
        lines += ['', f'原始运行日志：{suite / "worker_stdout.log"}', '', '训练日志和模型均保存在本地，不自动提交Kaggle。', '']
        temporary = output / '训练进度.md.tmp'
        temporary.write_text('\n'.join(lines), encoding='utf-8')
        replace_retry(temporary, output / '训练进度.md')

    try:
        with (suite / 'worker_stdout.log').open('ab', buffering=0) as log:
            worker = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(ROOT / 'scripts/run_transformer.py'),
                'train', '--suite', str(suite), '--seed', str(cfg['seed']), '--window', 'history40'],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW, close_fds=True)
            publish('starting')
            while worker.poll() is None:
                publish('running')
                time.sleep(15)
            returncode = worker.returncode
        if returncode:
            text = (suite / 'worker_stdout.log').read_text(encoding='utf-8', errors='replace')[-3500:]
            publish('failed', returncode, text)
            notice('V3训练遇到异常，已保存日志和已有断点。请查看V3全量训练目录。')
            raise SystemExit(returncode)
        if not (suite / name / 'metrics.json').exists():
            raise RuntimeError('Worker ended without complete metrics')
        publish('complete', 0)
        notice('V3首轮两组全量训练和最终预测已完成，结果与候选已保存。请查看训练报告；尚未自动提交Kaggle。')
    except SystemExit:
        raise
    except Exception:
        error = traceback.format_exc()
        (suite / 'supervisor_error.txt').write_text(error, encoding='utf-8')
        publish('supervisor_failed', error=error[-2500:])
        # If logging supervision fails, do not terminate a healthy training worker.
        if worker is not None and worker.poll() is None:
            worker.wait()
        notice('V3后台管理遇到异常，请检查任务状态和日志。')
        raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()
