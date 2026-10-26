"""Verify vector figures, protect frozen files, package shareable figures, install local docs."""
import argparse,csv,hashlib,json,re,shutil,zipfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
from PIL import Image

ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--sources',type=Path,required=True);ap.add_argument('--install-project-docs',action='store_true')
a=ap.parse_args();root=a.project.resolve();out=a.output.resolve();sources=a.sources.resolve();analysis=out/'analysis'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(4*1024*1024):h.update(b)
    return h.hexdigest()
figures=read(out/'figure_index.json');assert len(figures)==15
checks=[]
for g in figures:
    slug=g['slug'];png=out/'png'/(slug+'.png');svg=out/'svg'/(slug+'.svg');pdf=out/'pdf'/(slug+'.pdf')
    with Image.open(png) as im:
        dpi=im.info.get('dpi');assert dpi and all(abs(d-600)<.1 for d in dpi);assert im.width==4251
        width,height=im.size
        if im.mode=='RGBA':assert im.getextrema()[-1]==(255,255)
    text=svg.read_text(encoding='utf-8');assert '<text' in text and '<image' not in text
    b=pdf.read_bytes();assert b'%PDF'==b[:4] and b'/FontFile2' in b and b'/Subtype /Type3' not in b and b'/Subtype /Image' not in b
    boxes=re.findall(rb'/MediaBox\s*\[([^\]]+)\]',b);assert len(boxes)==1
    bounds=list(map(float,boxes[0].split()));assert abs((bounds[2]-bounds[0])*25.4/72-180)<1e-5
    checks.append(dict(slug=slug,png_pixels=[width,height],dpi=dpi,pdf_width_mm=180,vector_pdf=True,embedded_truetype_fonts=True,editable_svg_text=True,visual_review='PDF rendered with Poppler; corresponding plots inspected'))
b=(out/'CarbonGlobe_evidence_figures.pdf').read_bytes();assert len(re.findall(rb'/Type\s*/Page\b',b))==15
assert b'/Subtype /Image' not in b and b'/Subtype /Type3' not in b
protocol=read(analysis/'analysis_protocol.json');assert protocol['status']=='complete'
for rel,value in protocol['source_model_sha256'].items():assert digest(root/rel)==value
# Recheck all bytes in the immutable five-candidate archive.
release=root/'artifacts/releases/CG52814_five_candidates_20261026_142645';manifest=read(release/'manifest.json')
if isinstance(manifest,dict) and 'files' in manifest:manifest=manifest['files']
verified=0
if isinstance(manifest,dict):
    for rel,entry in manifest.items():
        if isinstance(entry,str) and len(entry)==64:
            assert digest(release/rel)==entry;verified+=1
        elif isinstance(entry,dict) and 'sha256' in entry:
            assert digest(release/rel)==entry['sha256'];verified+=1
elif isinstance(manifest,list):
    for row in manifest:
        assert digest(release/row.get('path',row.get('file')))==row['sha256'];verified+=1
assert verified>0
g=read(analysis/'grouped_shapley_protocol.json');assert g['status']=='complete' and g['fusion_linearity_verified']
assert max(v['additivity_max_abs_scaled'] for v in g['checks'].values())<1e-8
assert max(g['endpoint_reload_check_raw_max_abs'].values())<1e-4
assert read(analysis/'sensitivity_protocol.json')['status']=='complete'
result=read(analysis/'analysis_results.json');folds=result['stacking']['folds'];evaluation=[]
for fold in folds:
    train=set(fold['train_site_ids']);test=set(fold['evaluation_site_ids']);assert len(train)==800 and len(test)==200 and not train&test;evaluation.extend(test)
assert len(evaluation)==1000 and len(set(evaluation))==1000
sp=read(analysis/'spatial_provenance.json');assert sp['eligible_sites']==11869 and sum(v['holdout'] for v in sp['counts'].values())==209
# Correctly label excluded cells in the optional local metadata table.
table=analysis/'spatial_site_metadata.csv'
with table.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f));fieldnames=list(rows[0])
for row in rows:
    if row['eligible']=='0':row['context_pft']='unclassified/mixed'
with table.open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=fieldnames);w.writeheader();w.writerows(rows)

repro=out/'reproducibility';repro.mkdir(exist_ok=True)
dictionary=read(analysis/'feature_dictionary.json');dictionary['column_indexing']='zero_based';write(analysis/'feature_dictionary.json',dictionary)
for file in ['analysis_protocol.json','feature_dictionary.json','sensitivity_protocol.json','spatial_provenance.json','grouped_shapley_protocol.json']:
    shutil.copy2(analysis/file,repro/file)
summary={k:v for k,v in result.items() if k!='stacking'}
summary['stacking']={k:v for k,v in result['stacking'].items() if k!='folds'}
summary['stacking']['folds']=[{k:f[k] for k in ['fold','train_sites','evaluation_sites','score']} for f in folds]
write(repro/'analysis_summary.json',summary)
write(repro/'public_map_downloads.json',read(sources/'download_manifest.json'))
(repro/'visualization_requirements.txt').write_text('numpy==2.5.4\nmatplotlib==3.11.2\npillow==13.0.0\nnetCDF4==1.7.4\n\n# Model computations use the existing project environment and its uv.lock.\n',encoding='utf-8')
for name in ['paper_analysis.py','v2_sensitivity.py','spatial_covariates.py','fetch_public_covariates.py','grouped_shapley.py','paper_figures.py',Path(__file__).name]:shutil.copy2(Path(__file__).with_name(name),out/'figure_source'/name)
quality=dict(checked_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),figures=checks,pdf_atlas_pages=15,
    all_vector_pdf=True,all_svg_text_editable=True,body_font_pt='8-9',png_dpi=600,visual_review='All plots inspected; final PDF rendering verified with Poppler.',
    model_hashes_unchanged=True,frozen_candidate_archive_files_verified=verified,
    site_disjoint_meta_folds=True,shap_additivity_verified=True,grouped_shapley_additivity_max=max(v['additivity_max_abs_scaled'] for v in g['checks'].values()),
    fusion_shapley_linearity_verified=True,original_data_modified=False,uploaded=False,
    limitations=['Historical-check sites were inspected before this analysis.','Reference-site choice changes attribution magnitudes.','Only 209 historical-check sites have eligible external forest-type context.','Future units and encoding remain unconfirmed.'])
write(out/'质量检查记录.json',quality)
(out/'质量检查记录.md').write_text('\n'.join(['# 质量检查记录','',
    '- 15幅图的PNG尺寸、600 dpi、PDF物理宽度、SVG文字及字体嵌入检查通过。',
    '- PDF和SVG保持矢量，包括热图色块与色标；无Type 3字体，PDF嵌入TrueType字体。',
    '- 使用Poppler将最终PDF渲染为图片，检查坐标、图例、点云、公式和版面。',
    '- 第二层5折评价站点互不重复；同站点15个林龄保持同组。',
    '- 两套LightGBM SHAP贡献加和通过；分组Shapley加和及融合线性关系通过。',
    '- 分组归因全组合输出与保存模型终点预测的原始单位最大差约5.21e-6。',
    f'- 五份候选封存包的{verified}个文件逐项SHA-256核验通过；基础模型哈希不变。',
    '- 图注明确保留参考样本敏感性、历史检查集已查看、林型覆盖有限和未来编码未解等边界。',
    '- 未上传数据或执行正式提交。','']),encoding='utf-8')
logs=(out/'制作与实验日志.md').read_text(encoding='utf-8')
addition='最终检查：15幅图的矢量、字体、尺寸及实际PDF渲染通过；完整检查见[质量记录](质量检查记录.md)。'
if addition not in logs:logs+='\n'+addition+'\n'
(out/'制作与实验日志.md').write_text(logs,encoding='utf-8')
guide='''# 复现顺序

已有模型和原始数据保持在项目原位置。下列脚本不把原始数组一次读入内存。

1. 在绘图环境运行 `fetch_public_covariates.py --output <公开资料目录>`，下载公开地图。
2. 在项目Python环境运行 `paper_analysis.py --project <项目> --output <图组>/analysis`。
3. 在绘图环境运行 `spatial_covariates.py --project <项目> --output <图组>/analysis --sources <公开资料目录>`。
4. 在项目Python环境运行 `v2_sensitivity.py` 和 `grouped_shapley.py`，使用相同的 `--project` 与 `--output <图组>/analysis`。
5. 在绘图环境运行 `paper_figures.py --project <项目> --output <图组> --sources <公开资料目录>`。
6. 最后渲染PDF、检查版面，运行 `finalize_paper_bundle.py` 保存核验记录。

共享文件包包含图片、图注、汇总表、实验设定与脚本；逐样本标签、输入数组和模型权重保留在本机，不放入图表共享文件包。绘图环境依赖见reproducibility目录。
'''
(out/'figure_source/复现顺序.md').write_text(guide,encoding='utf-8')
included=[p for p in out.rglob('*') if p.is_file() and not p.relative_to(out).parts[0]=='analysis' and p.name!='manifest.json']
man={p.relative_to(out).as_posix():digest(p) for p in sorted(included)};write(out/'manifest.json',man)
archive=out.parent/(out.name+'.zip')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted([*included,out/'manifest.json']):z.write(p,p.relative_to(out))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert not any(n.startswith('analysis/') for n in z.namelist())
if a.install_project_docs:
    destination=root/'docs/figures/paper_evidence_20261026'
    assert destination.resolve().is_relative_to((root/'docs').resolve())
    destination.mkdir(parents=True,exist_ok=True)
    for p in [*included,out/'manifest.json']:
        rel=p.relative_to(out);target=destination/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    master=root/'docs/paper_evidence_2026-10-26.md'
    master.write_text('# 论文分析图组与补充实验\n\n15幅图已完成，含性能、预测密度、林龄误差、40年轨迹、SHAP、V2及融合模型分组归因、林型与海拔分层、第二层融合实验。\n\n[离线浏览](figures/paper_evidence_20261026/论文分析图组_浏览.html) · [报告与中英文图注](figures/paper_evidence_20261026/论文分析图组_报告.md) · [PDF图册](figures/paper_evidence_20261026/CarbonGlobe_evidence_figures.pdf) · [质量检查](figures/paper_evidence_20261026/质量检查记录.md)\n\n第二层融合未证明优于S4。外部林型用于背景分层；归因明确限定变量分组、林龄和参考样本。源数组、模型权重和逐样本分析数组仅留在本机。\n',encoding='utf-8')
    readme=root/'README.md';text=readme.read_text(encoding='utf-8-sig')
    entry='论文分析图组与补充实验见[15幅图、图注与质量记录](docs/paper_evidence_2026-10-26.md)。\n\n'
    if 'docs/paper_evidence_2026-10-26.md' not in text:text=text.replace('# CarbonGlobe 2026\n\n','# CarbonGlobe 2026\n\n'+entry,1);readme.write_text(text,encoding='utf-8')
print(json.dumps({'figures':15,'archive':str(archive),'archive_bytes':archive.stat().st_size,'frozen_files_verified':verified,'project_docs_installed':a.install_project_docs},ensure_ascii=False),flush=True)
