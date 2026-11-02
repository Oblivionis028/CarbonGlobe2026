"""Full-site early20 tree diagnostics: fit no late climate or late training labels."""
from pathlib import Path
import gc
import time
import numpy as np
import lightgbm as lgb
from .core import AGES,SCALE,now,sha256
from .data import combine_features
from .profile_data import ARMS,age_profile,tree_features,endpoint,status,source_preserved,read_json,write_json,replace_retry
from .profile_lgb import ContextSequence


def summary(x):
    x=np.asarray(x,dtype='float32')
    if x.ndim!=4 or x.shape[2:]!=(12,136) or len(x.shape)!=4:raise ValueError('Unexpected actual climate window')
    return np.concatenate([x.mean((1,2),dtype='float64'),
        x[:,-5:].mean((1,2),dtype='float64')-x[:,:5].mean((1,2),dtype='float64'),
        x.std(2,dtype='float64').mean(1)],1).astype('float32')


def prepare_windows(cfg,suite):
    suite=Path(suite);dest=suite/'early20_tree_cache';dest.mkdir(exist_ok=True)
    if (dest/'ready.json').exists():return dest
    raw=np.load(Path(cfg['data_dir'])/'data_global/glob_X_fea.npy',mmap_mode='r')
    for split,count in [('train',52814),('val',338),('holdout',1000)]:
        ids=np.load(Path(cfg['cache'])/(split+'_ids.npy'),mmap_mode='r')
        y=np.load(Path(cfg['cache'])/(split+'_y.npy'),mmap_mode='r')
        for start in ([0] if split=='train' else [0,20]):
            name=split if start==0 else 'late_'+split
            xout=np.lib.format.open_memmap(dest/(name+'_features.npy'),mode='w+',dtype='float32',shape=(count*15,416))
            target=np.lib.format.open_memmap(dest/(name+'_target.npy'),mode='w+',dtype='float32',shape=(count*15,2))
            prof=np.lib.format.open_memmap(dest/(name+'_profile.npy'),mode='w+',dtype='float32',shape=(count,30))
            for first in range(0,count,64):
                stop=min(first+64,count)
                climate=np.array(raw[ids[first:stop],start:start+20],dtype='float32')
                initial=np.array(y[first:stop,:,start],dtype='float32')
                xout[first*15:stop*15]=combine_features(summary(climate),initial,AGES+start)
                target[first*15:stop*15]=(np.array(y[first:stop,:,start+20,:2]).reshape(-1,2)/SCALE).astype('float32')
                prof[first:stop]=age_profile(initial)
            xout.flush();target.flush();prof.flush()
            del xout,target,prof
            status(suite,'early_lgb','prepared_window',split=name,sites=count,climate_start=start,years=20)
    write_json(dest/'ready.json',{'completed_at':now(),'train_window':[0,20],
        'late_training_inputs_used':False,'late_training_labels_used':False,
        'label':'scaled end state at relative year20 minus scaled initial value',
        'site_counts':{'train':52814,'val':338,'holdout':1000}})
    return dest


def run(cfg,suite,seed):
    suite=Path(suite);root=suite/('lgb_early20_seed'+str(seed));root.mkdir(exist_ok=True)
    if (root/'metrics.json').exists():return read_json(root/'metrics.json')
    started=time.perf_counter();cache=prepare_windows(cfg,suite)
    params=dict(objective='regression_l2',metric='l2',learning_rate=.05,num_leaves=63,
        min_data_in_leaf=50,max_bin=127,feature_fraction=1.,bagging_fraction=.9,bagging_freq=1,
        lambda_l2=1.,num_threads=cfg['lgb_threads'],verbosity=-1,deterministic=True,force_col_wise=True,seed=seed)
    data={s:{'x':np.load(cache/(s+'_features.npy'),mmap_mode='r'),
             'y':np.load(cache/(s+'_target.npy'),mmap_mode='r'),
             'profile':np.load(cache/(s+'_profile.npy'),mmap_mode='r')}
             for s in ['train','val','holdout','late_val','late_holdout']}
    result={}
    for arm in ARMS:
        predictions={s:np.empty_like(d['y']) for s,d in data.items() if s!='train'}
        for j,name in enumerate(['height','agb']):
            saved=root/(arm+'_'+name+'.txt')
            if not saved.exists():
                train=data['train'];val=data['val']
                labels=np.asarray(train['y'][:,j],dtype='float64')-np.asarray(train['x'][:,408+j],dtype='float64')/SCALE[j]
                sequence=ContextSequence(train['x'],train['profile'],arm)
                tr=lgb.Dataset(sequence,label=labels,params=params)
                va=lgb.Dataset(tree_features(val['x'],val['profile'],np.arange(len(val['x'])),arm),
                    label=np.asarray(val['y'][:,j])-np.asarray(val['x'][:,408+j])/SCALE[j],reference=tr,params=params)
                last=[time.perf_counter()]
                def callback(env):
                    if time.perf_counter()-last[0]>=25 or env.iteration==0:
                        status(suite,'early_lgb','training',seed=seed,arm=arm,target=name,iteration=env.iteration+1)
                        last[0]=time.perf_counter()
                callback.order=20
                model=lgb.train(params,tr,num_boost_round=cfg['lgb_rounds'],valid_sets=[va],
                    callbacks=[lgb.early_stopping(cfg['lgb_patience'],verbose=False),callback])
                temp=saved.with_suffix('.txt.tmp');model.save_model(str(temp),num_iteration=model.best_iteration);replace_retry(temp,saved)
                del tr,va,labels,model;gc.collect()
            model=lgb.Booster(model_file=str(saved))
            for split,pred in predictions.items():
                d=data[split]
                for first in range(0,len(pred),4096):
                    rows=np.arange(first,min(first+4096,len(pred)))
                    pred[rows,j]=model.predict(tree_features(d['x'],d['profile'],rows,arm),num_threads=cfg['lgb_threads'])+np.asarray(d['x'][rows,408+j])/SCALE[j]
        results={}
        for split,pred in predictions.items():
            np.save(root/(arm+'_'+split+'_endpoint.npy'),pred,allow_pickle=False)
            count=338 if split.endswith('val') else 1000
            start=20 if split.startswith('late_') else 0
            key={'val':'validation','holdout':'historical_check','late_val':'late_validation','late_holdout':'late_historical_check'}[split]
            results[key]={'endpoint':endpoint(pred,data[split]['y'],np.tile(AGES+start,count)),'start':start,'years':20}
        results['model_sha256']={name:sha256(root/(arm+'_'+name+'.txt')) for name in ['height','agb']}
        result[arm]=results
    value={'finished_at':now(),'window':'early20','seed':seed,'results':result,
        'seconds':time.perf_counter()-started,'late_window_used_for_checkpoint_selection':False,
        'scope':'all 52814 training sites, 15 ages; train first20 and evaluate next20 with one supplied boundary state',
        'source_preservation':source_preserved(cfg,suite),'uploaded':False}
    write_json(root/'metrics.json',value);status(suite,'early_lgb','complete',seed=seed)
    return value
