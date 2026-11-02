"""Publish readable progress without changing training code or parameters."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
pointer_path=CHAT/'outputs/P1_当前任务.json'
pointer=json.loads(pointer_path.read_text(encoding='utf-8'))
suite=Path(pointer['suite'])
if '--launch' in sys.argv:
    with (suite/'logs/monitor.stderr.log').open('a',encoding='utf-8') as err:
        child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve())],
            stdout=subprocess.DEVNULL,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
    print(json.dumps({'progress_monitor_pid':child.pid,'progress_md':str(suite/'训练进度.md')}))
    sys.exit(0)

for _ in range(960):
    try:
        state=json.loads((suite/'state.json').read_text(encoding='utf-8'))
        p=json.loads((suite/'worker_progress.json').read_text(encoding='utf-8'))
        hp=suite/'history.json'
        history=json.loads(hp.read_text(encoding='utf-8')) if hp.exists() else []
        lines=['# P1生态状态跨时期实验进度','', '最近训练记录：'+p['updated_at'],'',
            '状态：'+state['status']+'；阶段：'+p['stage'], '',
            '两组均不含注意力；一组独立输出，另一组用预测树高辅助其他生态状态更新。', '',
            '训练使用全部52,814站点与15林龄，每个完整轮次792,210条20年轨迹。前20年拟合，训练结束后评价后20年。', '',
            '完整轮次已完成：'+str(len(history))+'；上限40轮，按预定早停。']
        if 'epoch' in p:lines+=['当前轮次：'+str(p['epoch'])]
        if 'sites_seen' in p:lines+=['本轮已完成站点：'+str(p['sites_seen'])+'/52814']
        if history:
            h=history[-1]
            lines+=['','| 最近完整轮次 | 独立输出验证MSE | 树高关联验证MSE | 本轮耗时秒 |','|---|---:|---:|---:|',
                f"| {h['epoch']} | {h['validation']['independent']['score']:.8f} | {h['validation']['height_conditioned']['score']:.8f} | {h['seconds']:.1f} |"]
        if state.get('error'):lines+=['','异常：',state['error']]
        lines+=['','这些是前20年验证分数，不是公开榜分数。后期评价在训练完成后进行。',
            '原数据和0.085保留；本任务不生成或上传提交文件。','']
        temp=suite/'训练进度.md.tmp';temp.write_text('\n'.join(lines),encoding='utf-8')
        os.replace(temp,suite/'训练进度.md')
        pointer.update(status=state['status'],native_pid=state['pid'],last_training_update=p['updated_at'],
            phase=p['stage'],completed_epochs=len(history),progress_md=str(suite/'训练进度.md'))
        temp=pointer_path.with_suffix('.json.tmp');temp.write_text(json.dumps(pointer,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(temp,pointer_path)
        if state['status'] in ['complete','failed']:break
    except (FileNotFoundError,PermissionError,json.JSONDecodeError):pass
    time.sleep(15)
