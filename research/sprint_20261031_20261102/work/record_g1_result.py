"""Record the confirmed manual submission without altering earlier sealed evidence."""
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
OUT = CHAT / 'outputs/突破0085_20261031'
now = lambda: datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


receipt = read(OUT / 'G1_官方提交结果_20261031.json')
official = receipt['official_G1']
assert receipt['read_success'] and official['status'].endswith('COMPLETE')
assert official['reference'] == 57827509 and float(official['public_score_api']) == .085
before = (CHAT / 'outputs/CarbonGlobe_当前最佳公开模型.json').read_bytes()
status_path = CHAT / 'outputs/突破0085_提交当前任务.json'
status = read(status_path)
path = Path(status['candidate'])
assert hashlib.sha256(path.read_bytes()).hexdigest() == status['candidate_sha256']
status.update(updated_at=now(), status='public_result_confirmed_tie',
              public_G1_score=.085, official_G1_reference=57827509,
              public_improvement_confirmed=False, training_active=False,
              official_result_receipt=str(OUT / 'G1_官方提交结果_20261031.json'),
              daily_submissions_remaining_at_receipt=receipt['allowance']['num_allowed_now'],
              original_best_pointer_unchanged=True)
for dest in (status_path, OUT / '当前进度.json'):
    write(dest, status)
report = OUT / 'G1结果与下一步_20261031.md'
report.write_text('''# G1提交结果与下一步

G1的官方公开分数为 **0.085**，提交编号57827509，状态为COMPLETE。与原最好成绩在官方显示的三位小数上持平，没有证实提分。保留原0.085模型、文件和当前最好模型记录。

## 已完成的比较

下面四种组合的树高均与原0.085逐值相同，只改变AGB分支。每一格都使用已完成52,814站点、15林龄、40年训练的模型，树与GRU各占50%，未搜索融合比例。

| AGB树 | AGB GRU | 官方公开分数 |
|---|---|---:|
| 旧三树 | 旧三个GRU | 0.085 |
| 新三树 | 新三个GRU | 0.086 |
| 新三树 | 旧三个GRU | 0.087 |
| 旧三树 | 新三个GRU，G1 | 0.085 |

四个另外训练的完整40年树模型也已结束，全部未通过预先规定的本地比较门槛，未生成提交文件。当前没有训练在后台进行。

## 如何解释这次结果

补齐G1后，不能再把缺少这组比较当成尚未检验的提分机会。新GRU未显示明确公开优势，新树在已评分的两种搭配中更差。三位小数不足以判断极小差异，也不能据此证明哪一类模型永远无效。

此前约0.0839的G1估计依赖两个条件：显示分数舍入造成的误差足够小，以及未知公开评分子集与全部测试行的交叉项接近。实际0.085没有证实这个点估计对应的提分。不能拿该估计继续指导公开榜权重搜索；也不能单凭持平断言数据有错。

截至官方回执的13:21，今天已用5次，剩余0次。没有自动上传，没有更改最终提交选择。

## 继续做什么

先独立抽查原始数组到现有模型输入的数值和顺序，覆盖训练、验证、历史检查及两个测试情景。重点检查三段环境统计、15林龄初态、目标缩放、样例编号顺序，以及训练近乎恒定的输入在未来归一化后是否异常。只读原始数据，分批处理，不读取隐藏标签。

若找到处理错误，先复现并修正，再评估是否需要重训。若没有发现错误，则把输入分布差异和当前验证设计作为待检验假设，重新规定下一项训练的目的和判断标准；不再仅靠增加复杂度或变换融合比例。

当前结论：**0.085瓶颈尚未突破，原因尚未被单一错误解释。**
''', encoding='utf-8')
status['result_report'] = str(report)
for dest in (status_path, OUT / '当前进度.json'):
    write(dest, status)
assert before == (CHAT / 'outputs/CarbonGlobe_当前最佳公开模型.json').read_bytes()
shutil.copy2(Path(__file__), OUT / 'source' / Path(__file__).name)
print(json.dumps({'status': status['status'], 'public_score': .085,
                  'remaining_at_receipt': receipt['allowance']['num_allowed_now'],
                  'best_pointer_unchanged': True}, ensure_ascii=True))
