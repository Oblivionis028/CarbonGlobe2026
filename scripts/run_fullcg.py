from __future__ import annotations
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from carbonglobe.core import load_config, new_run, now, read_json, sha256, source_fingerprint, write_json


def preserved_files(config):
    artifact = Path(config['artifact_dir'])
    frozen = artifact / 'releases/V1.0.1_LightGBM_nonnegative_20261025'
    manifest = read_json(frozen / 'manifest.json')
    records = {}
    for name, digest in manifest['files'].items():
        path = frozen / name
        if sha256(path) != digest:
            raise ValueError('Frozen V1 release differs from its manifest: ' + name)
        records[str(path)] = digest
    old_v2 = artifact / 'runs/20261026_004542_469474_v2_paired_gru_full'
    for name in ['best_direct.pt', 'best_recursive.pt', 'normalization.npz', 'metrics.json']:
        records[str(old_v2 / name)] = sha256(old_v2 / name)
    return records


def queued(run, output, family, stage):
    info = {'updated_at': now(), 'run': str(run), 'status': stage, 'train_sites': 52814,
            'validation_sites': 338, 'historical_check_sites': 1000, 'training_trajectories': 792210}
    write_json(run / 'progress.json', info)
    write_json(output / (family + '_CG扩展训练进度.json'), info)
    text = (f'# {family} CG扩展训练进度\n\n更新时间：{now()}。\n\n'
            f'当前状态：{stage}。\n\n训练52,814个历史站点、792,210条轨迹；保留338个验证站点和1,000个历史检查站点。\n\n'
            'V1先运行，V2随后自动接续，以适应16GB内存。旧模型保留。\n\n'
            f'运行目录：`{run}`。\n')
    (output / (family + '_CG扩展训练进度.md')).write_text(text, encoding='utf-8')


def suite(args):
    from carbonglobe.fullcg_data import prepare_expanded
    output = Path(args.outputs).resolve()
    output.mkdir(parents=True, exist_ok=True)
    configs = [load_config(ROOT / 'configs' / name) for name in ['v1_cg_expanded.json', 'v2_cg_expanded.json']]
    runs = {c['family']: new_run(c, c['family'].lower() + '_cg_52814') for c in configs}
    journal_path = output / 'CG扩展训练任务.json'
    journal = {'started_at': now(), 'pid': os.getpid(), 'status': 'preparing',
               'runs': {k: str(v) for k, v in runs.items()}, 'order': ['V1', 'V2'],
               'training_sites': 52814, 'validation_sites': 338, 'historical_check_sites': 1000,
               'reason_for_sequential_execution': '16GB system RAM; approximately 4.3GB available at preparation',
               'uploaded': False}
    awake = False
    try:
        if os.name == 'nt':
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        preserved = preserved_files(configs[0])
        write_json(output / 'CG扩展训练_旧版本校验.json', {'checked_at': now(), 'files': preserved, 'before_verified': True})
        before, _ = source_fingerprint(configs[0])
        queued(runs['V1'], output, 'V1', 'preparing')
        queued(runs['V2'], output, 'V2', 'queued')
        write_json(journal_path, journal)
        cache = prepare_expanded(configs[0], lambda message: print(message, flush=True))
        journal['cache'] = str(cache)
        journal['cache_identity_hash'] = read_json(cache / 'metadata.json')['identity_hash']
        journal['jobs'] = {}
        for config in configs:
            family = config['family']
            log_file = output / (family + '_CG扩展训练_console.log')
            command = [sys.executable, '-u', str(Path(__file__).resolve()), 'worker', '--run', str(runs[family]),
                       '--cache', str(cache), '--outputs', str(output)]
            journal['status'], journal['current_family'] = 'training', family
            with log_file.open('a', encoding='utf-8') as stream:
                child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                journal['jobs'][family] = {'pid': child.pid, 'started_at': now(), 'log': str(log_file), 'status': 'running'}
                write_json(journal_path, journal)
                returncode = child.wait()
            journal['jobs'][family].update({'returncode': returncode, 'finished_at': now(),
                                           'status': 'complete' if returncode == 0 else 'failed'})
            write_json(journal_path, journal)
        after, _ = source_fingerprint(configs[0])
        if before != after:
            raise ValueError('Original source metadata changed')
        for path, digest in preserved.items():
            if sha256(path) != digest:
                raise ValueError('Preserved old model changed: ' + path)
        write_json(output / 'CG扩展训练_旧版本校验.json', {'checked_at': now(), 'files': preserved,
                   'before_verified': True, 'after_verified': True, 'source_fingerprint_unchanged': before == after})
        journal['status'] = 'complete' if all(job['returncode'] == 0 for job in journal['jobs'].values()) else 'completed_with_failure'
        journal['finished_at'] = now()
        write_json(journal_path, journal)
        report = ['# CG扩大训练结果', '', f'完成时间：{now()}。', '',
                  '两版本均使用52,814个历史站点训练。338个验证站点和1,000个历史检查站点保留。历史检查集前期已查看，不能称为新的盲测。', '',
                  '| 模型 | 历史验证MSE | 历史检查MSE |', '|---|---:|---:|',
                  '| 原V1.0.1，3,035站点 | 0.036097 | 0.036881 |',
                  '| 原V2直接组，3,035站点 | 0.032797 | 0.033315 |',
                  '| 原V2逐年组，3,035站点 | 0.031492 | 0.031319 |']
        for family, run in runs.items():
            if not (run / 'metrics.json').exists():
                report += [f'| 扩大训练{family} | 运行失败，见日志 | — |']
                continue
            m = read_json(run / 'metrics.json')
            if family == 'V1':
                report += [f'| 扩大训练V1 | {m["validation"]["nonnegative"]["score"]:.6f} | {m["historical_check"]["nonnegative"]["score"]:.6f} |']
            else:
                for mode, v in m['results'].items():
                    report += [f'| 扩大训练V2 {mode} | {v["endpoint"]["nonnegative"]["score"]:.6f} | {v["historical_check"]["endpoint"]["nonnegative"]["score"]:.6f} |']
        report += ['', '表中为两个比赛目标的MSE，统一将最终负预测置为0后计算。扩大数据同时改变了训练更新次数和归一化统计，不能把全部差异单独归因于样本数量。', '',
                   '这些是历史数据成绩；尚未进行新的Kaggle提交。未来初始状态的含义仍待确认。原始数据和旧封存文件校验通过。', '']
        (output / 'CG扩大训练结果报告.md').write_text('\n'.join(report), encoding='utf-8')
    except Exception as error:
        journal.update({'status': 'failed', 'error': str(error), 'updated_at': now()})
        write_json(journal_path, journal)
        (output / 'CG扩展训练_pipeline_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['suite', 'worker'])
    parser.add_argument('--outputs', required=True)
    parser.add_argument('--run')
    parser.add_argument('--cache')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.stage == 'suite':
        suite(args)
    else:
        from carbonglobe.fullcg_workflow import execute
        execute(load_config(Path(args.run) / 'config.json'), Path(args.cache), Path(args.run), Path(args.outputs), args.resume)


if __name__ == '__main__':
    main()
