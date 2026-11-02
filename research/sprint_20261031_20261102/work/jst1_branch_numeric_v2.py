"""Mechanical truth-precision correction to the frozen three-formula diagnosis.

Keep original formulas, components, and selected epoch. Compare to original
float64 Y40/SCALE, exactly as the training evaluator did, rather than the cached
float32 copy. This amendment is explicitly post-finalization, not preregistration.
"""
from pathlib import Path
import importlib.util
import json
import shutil
import numpy as np

ROOT=Path(__file__).resolve().parent
FILE=ROOT/'independent_recovery_plan/jst1_fixed_branch_diagnostics.py'
spec=importlib.util.spec_from_file_location('original_fixed_diagnosis',FILE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert m.sha(FILE)=='86973bdae844bcbd60626ff7f15964335c177ace0cea08ac7c7db5195b7a5971'
original_register=m.register;original_components=m.historical_components
amendment={'recorded_at':m.now(),'reason':'use identical float64 rawY40/SCALE truth as canonical JST evaluator',
    'original_float32_cached_truth_preserved':True,'formulas_epoch_or_weight_changed':False,
    'correction_recorded_after_model_finalization':True,'not_blind_preregistration':True,
    'wrapper_sha256':m.sha(__file__),'original_diagnostic_source_sha256':m.sha(FILE)}
def registered():
    return {**original_register(),'numeric_precision_amendment':amendment}
def components():
    answer,verified=original_components();index=m.read(m.CACHE/'metadata.json')['sha256']
    for split,n in m.COUNTS.items():
        file=m.CACHE/(split+'_y.npy');assert m.sha(file)==index[file.name]
        annual=np.load(file,mmap_mode='r',allow_pickle=False)
        truth=(np.asarray(annual[:,:,40,:2],dtype='float64')/np.array([10.90645,3.39567])).reshape(n*15,2)
        np.testing.assert_array_equal(truth.astype('float32'),answer[split]['truth'].astype('float32'))
        answer[split]['truth']=truth;verified[str(file)]=index[file.name]
    return answer,verified
m.register=registered;m.historical_components=components
m.OUT=m.CHAT/'outputs/JST1_fixed_branch_numeric_v2_20261101'
m.run()
shutil.copy2(__file__,m.OUT/'numeric_precision_wrapper.py')
m.write(m.OUT/'numeric_precision_amendment.json',amendment)
m.write(m.OUT/'manifest.json',{'files':{p.relative_to(m.OUT).as_posix():m.sha(p)
    for p in m.OUT.rglob('*') if p.is_file() and p.name!='manifest.json'}})
print(json.dumps({'diagnostic_output':str(m.OUT),'original_protocol_unchanged':True,
    'precision_only_amendment':True},ensure_ascii=True))
