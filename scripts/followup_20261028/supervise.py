"""One GPU pipeline with independent CPU audit and a final all-task notification."""
from pathlib import Path
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import traceback

P=Path(r'D:\KAGGLE\CarbonGlobe2026')
sys.dont_write_bytecode=True
sys.path.insert(0,str(P/'scripts/resilient_v2'))
from io_support import read_json,write_json,replace_retry
from datetime import datetime


def now():return datetime.now().astimezone().isoformat(timespec='seconds')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite',type=Path,required=True);args=parser.parse_args()
    suite=args.suite;cfg=read_json(suite/'followup_config.json');out=Path(cfg['output'])
    with (suite/'supervisor.lock').open('x',encoding='utf-8') as f:f.write(str(os.getpid()))
    started=now();worker=None;awake=bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    chrono=suite/'chronological';sub=out/'跨时期训练';sub.mkdir(exist_ok=True)
    def publish(stage,error=None):
        progress={};f=chrono/'transformer_early20_seed20261026_progress.json'
        if f.exists():progress=read_json(f)
        value={'updated_at':now(),'started_at':started,'stage':stage,'supervisor_pid':os.getpid(),
            'child_launcher_pid':worker.pid if worker else None,'suite':str(suite),'progress':progress,
            'legacy_complete':(suite/'legacy_corrected/complete.json').exists(),
            'CPU_analysis_complete':(suite/'analysis/complete.json').exists(),'error':error,'keep_awake_requested':awake}
        write_json(out/'任务状态.json',value)
        lines=['# 补充任务进度','',f'更新时间：{value["updated_at"]}。状态：{stage}。','',
            f'旧模型对照：{"完成" if value["legacy_complete"] else "运行中"}；CPU分项分析与规则核查：{"完成" if value["CPU_analysis_complete"] else "准备或运行中"}。','']
        if progress:
            lines+=[f'跨时期训练：{progress.get("stage")}；第{progress.get("epoch","—")}轮，本轮{progress.get("seen","—")}/792,210条轨迹。','']
            for a,b in progress.get('best',{}).items():lines+=[f'- {a}前期验证最佳MSE：{b["score"]:.8f}，第{b["epoch"]}轮。']
        if error:lines+=['','异常：'+error]
        lines+=['','20年模型仅用于跨时期检查，不作为40年提交模型。所有训练站点与林龄保持完整；不自动提交Kaggle。','']
        temp=out/'训练进度.md.tmp';temp.write_text('\n'.join(lines),encoding='utf-8');replace_retry(temp,out/'训练进度.md')
    def run(command,tag):
        nonlocal worker
        with (suite/(tag+'.log')).open('ab',buffering=0) as log:
            worker=subprocess.Popen(command,cwd=P,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,close_fds=True)
            while worker.poll() is None:publish(tag);time.sleep(15)
            if worker.returncode:raise RuntimeError(tag+' failed; see '+str(suite/(tag+'.log')))
    def notice(message):
        code='import ctypes;ctypes.windll.user32.MessageBoxW(0,'+repr(message)+",'CarbonGlobe补充任务通知',0x40)"
        subprocess.Popen([sys.executable,'-B','-X','utf8','-c',code],creationflags=subprocess.CREATE_NO_WINDOW,close_fds=True)
    try:
        while not (suite/'legacy_corrected/complete.json').exists():
            if (suite/'legacy_corrected/error.txt').exists():raise RuntimeError('Legacy reproduction needs attention')
            publish('waiting_legacy');time.sleep(10)
        training=Path(cfg['project'])/'scripts/run_transformer.py'
        earlycfg={**cfg,'output':str(sub),'first_full_run':'paired control/profile, seed20261026, early20 only',
                  'automatic_repeats':False,'automatic_training_after_preflight':True}
        write_json(suite/'chronological_config.json',earlycfg)
        run([sys.executable,'-B','-X','utf8',str(training),'prepare','--suite',str(chrono),'--config',str(suite/'chronological_config.json')],'chronological_prepare')
        protocol=read_json(chrono/'v3_prepared.json');protocol['first_run']='first20 full-site pair, seed20261026'
        protocol['repeats_and_early20']='Current task is early20; no automatic history40 repeats.';write_json(chrono/'v3_prepared.json',protocol)
        source=read_json(P/'artifacts/releases/20261028_011929_15age_profile_full_archive/early20_stats_provenance.json')
        import hashlib
        with (chrono/'early20_normalization.npz').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==source['expected_stats_sha256']
        write_json(chrono/'early20_stats_provenance.json',source)
        run([sys.executable,'-B','-X','utf8',str(suite/'followup_source/window_check.py'),'--suite',str(suite)],'late_input_isolation')
        run([sys.executable,'-B','-X','utf8',str(training),'preflight','--suite',str(chrono)],'chronological_preflight')
        run([sys.executable,'-B','-X','utf8',str(training),'train','--suite',str(chrono),'--seed','20261026','--window','early20'],'chronological_training')
        while not (suite/'analysis/complete.json').exists():
            if (suite/'analysis/error.txt').exists():raise RuntimeError('CPU audit failed; see analysis/error.txt')
            publish('waiting_CPU_analysis');time.sleep(15)
        run([sys.executable,'-B','-X','utf8',str(suite/'followup_source/finish.py'),'--suite',str(suite)],'final_report_and_archive')
        publish('complete');notice('四项补充任务已完成：旧模型预测、跨时期训练、分项诊断和生物学规则核查。报告与候选已保存，未自动提交Kaggle。')
    except Exception:
        error=traceback.format_exc();(suite/'supervisor_error.txt').write_text(error,encoding='utf-8');publish('failed',error[-2200:]);notice('补充任务遇到异常，日志和已有断点已保存，请检查任务状态。');raise
    finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':main()
