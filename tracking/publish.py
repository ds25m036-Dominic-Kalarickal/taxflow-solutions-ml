"""Publish the actual recorded offline training trials and selected artifacts to MLflow.
No fabricated timestamps, metrics or re-training. Safe to re-run for a completed model.
"""
import json, os, hashlib
from pathlib import Path
from mlflow import MlflowClient
ROOT=Path(__file__).resolve().parents[1]
a=ROOT/'artifacts'
m=json.loads((a/'manifest.json').read_text())
trials=json.loads((a/'trials.json').read_text())
for path,key in [(a/'model.joblib','model_sha256'),(ROOT/'data'/'payments_synthetic.csv','dataset_sha256'),(ROOT/'data'/'splits.csv','split_sha256')]:
    if hashlib.sha256(path.read_bytes()).hexdigest()!=m[key]: raise RuntimeError(f'Checksum mismatch: {path}')
c=MlflowClient(tracking_uri=os.getenv('MLFLOW_TRACKING_URI','http://localhost:5000'))
name='TaxFlow synthetic payment review'
exp=c.get_experiment_by_name(name)
eid=exp.experiment_id if exp else c.create_experiment(name)
existing=c.search_runs([eid],max_results=1000)
completed={r.data.tags.get('taxflow_key') for r in existing if r.info.status=='FINISHED'}
common={'dataset_version':m['dataset_version'],'dataset_sha256':m['dataset_sha256'],'split_sha256':m['split_sha256'],'training_source_sha256':m['training_source_sha256'],'seed':str(m['seed']),'synthetic':'true'}
def publish(name,params,metrics,files=(),folds=()):
    key=m['model_version']+':'+name
    if key in completed: return
    rid=c.create_run(eid,tags={'mlflow.runName':name,'taxflow_key':key,'record_type':'imported_offline_training'}).info.run_id
    try:
        for k,v in (common|params).items(): c.log_param(rid,k,str(v))
        for k,v in metrics.items(): c.log_metric(rid,k,float(v))
        for i,v in enumerate(folds): c.log_metric(rid,'fold_average_precision',float(v),step=i)
        for p in files: c.log_artifact(rid,str(p))
        c.set_terminated(rid,status='FINISHED')
    except Exception:
        c.set_terminated(rid,status='FAILED'); raise
for t in trials:
    publish(t['trial_id'],{'family':t['model'],**t['parameters']},{k:t[k] for k in ['cv_average_precision','cv_ap_std','cv_roc_auc']},folds=t['fold_ap'])
for name,key in [('baseline_prior','baseline_prior'),('baseline_heuristic','baseline_heuristic')]:
    publish(name,{'model':name},{'test_'+k:v for k,v in m[key].items() if isinstance(v,(int,float))})
publish('selected_model',{'model_version':m['model_version'],'model_sha256':m['model_sha256'],'selected_trial':m['selected_trial'],'threshold':m['threshold'],**m['parameters']},{'test_'+k:v for k,v in m['test'].items() if isinstance(v,(int,float))},files=[*a.glob('*'),ROOT/'data'/'payments_synthetic.csv',ROOT/'data'/'splits.csv',ROOT/'taxflow'/'train.py',ROOT/'taxflow'/'data.py',ROOT/'taxflow'/'schema.py'])
print('MLflow publication completed; experiment:',eid)
