"""Reproducible offline training. Run from repository root: python -m taxflow.train."""
import hashlib, json, platform
from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, ParameterGrid
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score, fbeta_score, confusion_matrix, accuracy_score, precision_recall_curve, brier_score_loss)
from taxflow.data import generate, DATASET_VERSION
from taxflow.schema import FEATURES,CATEGORICAL,NUMERIC
ROOT=Path(__file__).resolve().parents[1]
SEED=42

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path, obj): Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def build(model):
    return Pipeline([('preprocess',ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CATEGORICAL),('num',StandardScaler(),NUMERIC)])),('model',model)])
def scores(y, p, threshold):
    pred=(p>=threshold).astype(int)
    return dict(average_precision=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),
        precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),
        f1=float(f1_score(y,pred,zero_division=0)),f2=float(fbeta_score(y,pred,beta=2,zero_division=0)),
        accuracy=float(accuracy_score(y,pred)),brier=float(brier_score_loss(y,p)),
        review_rate=float(pred.mean()),confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist())
def run():
    a=ROOT/'artifacts'; d=ROOT/'data'; a.mkdir(exist_ok=True); d.mkdir(exist_ok=True)
    df=generate(); path=d/'payments_synthetic.csv'; df.to_csv(path,index=False)
    X=df[FEATURES]; y=df.needs_review
    tr,rest=train_test_split(np.arange(len(df)),test_size=.4,random_state=SEED,stratify=y)
    va,te=train_test_split(rest,test_size=.5,random_state=SEED,stratify=y.iloc[rest])
    pd.DataFrame({'row_id':np.concatenate([tr,va,te]),'split':np.repeat(['train','validation','test'],[len(tr),len(va),len(te)])}).to_csv(d/'splits.csv',index=False)
    grids=[('logistic',LogisticRegression,{'C':[.1,1,10],'max_iter':[1000],'random_state':[SEED]}),
           ('random_forest',RandomForestClassifier,{'n_estimators':[100],'max_depth':[4,8,None],'min_samples_leaf':[5,20],'random_state':[SEED],'n_jobs':[1]}),
           ('hist_gradient_boosting',HistGradientBoostingClassifier,{'max_iter':[100],'learning_rate':[.05,.1],'max_leaf_nodes':[7,15],'random_state':[SEED]})]
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    trials=[]; best=None; best_score=-1
    baseline=build(DummyClassifier(strategy='prior')); baseline.fit(X.iloc[tr],y.iloc[tr])
    for name,cls,grid in grids:
        for params in ParameterGrid(grid):
            model=build(cls(**params)); r=cross_validate(model,X.iloc[tr],y.iloc[tr],cv=cv,scoring={'ap':'average_precision','auc':'roc_auc'},n_jobs=1)
            row=dict(trial_id=f'{name}-{len(trials)+1:02d}',model=name,parameters=params,
                cv_average_precision=float(r['test_ap'].mean()),cv_ap_std=float(r['test_ap'].std()),cv_roc_auc=float(r['test_auc'].mean()),fold_ap=r['test_ap'].tolist())
            trials.append(row)
            if row['cv_average_precision']>best_score: best_score=row['cv_average_precision']; best=(model,row)
    model, chosen=best; model.fit(X.iloc[tr],y.iloc[tr]); valp=model.predict_proba(X.iloc[va])[:,1]
    curve=[{'threshold':float(t),'f2':float(fbeta_score(y.iloc[va],valp>=t,beta=2,zero_division=0)),
        'recall':float(recall_score(y.iloc[va],valp>=t,zero_division=0)), 'precision':float(precision_score(y.iloc[va],valp>=t,zero_division=0))} for t in np.arange(.05,.81,.01)]
    threshold=round(max(curve,key=lambda r:(r['f2'],r['threshold']))['threshold'],2)
    testp=model.predict_proba(X.iloc[te])[:,1]; basep=baseline.predict_proba(X.iloc[te])[:,1]
    rule=((X.iloc[te].cross_border & X.iloc[te].certificate_status.isin(['missing','expired'])) | ~X.iloc[te].contract_complete | ~X.iloc[te].vendor_data_complete).astype(float)
    metrics=scores(y.iloc[te],testp,threshold); base=scores(y.iloc[te],basep,.5); rule_metrics=scores(y.iloc[te],rule,.5)
    dataset_hash=sha(path); source_hash=hashlib.sha256(b''.join((ROOT/'taxflow'/f).read_bytes() for f in ['data.py','schema.py','train.py'])).hexdigest()
    model_path=a/'model.joblib'; joblib.dump(model,model_path,compress=3)
    model_hash=sha(model_path); model_version='taxflow-'+model_hash[:12]
    manifest=dict(dataset_version=DATASET_VERSION,dataset_sha256=dataset_hash,split_sha256=sha(d/'splits.csv'),training_source_sha256=source_hash,model_sha256=model_hash,model_version=model_version,seed=SEED,rows=len(df),positive_rate=float(y.mean()),splits={'train':len(tr),'validation':len(va),'test':len(te)},features=FEATURES,target='needs_review',selected_trial=chosen['trial_id'],selected_model=chosen['model'],parameters=chosen['parameters'],selection_metric='mean CV average precision',threshold=threshold,threshold_selection='validation F2',cv_average_precision=best_score,test=metrics,baseline_prior=base,baseline_heuristic=rule_metrics,versions={'python':platform.python_version(),'scikit-learn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'joblib':joblib.__version__},synthetic=True)
    write_json(a/'manifest.json',manifest); write_json(a/'trials.json',trials); pd.DataFrame(curve).to_csv(a/'threshold_curve.csv',index=False)
    pd.DataFrame({'row_id':te,'actual':y.iloc[te].to_numpy(),'probability':testp,'predicted':(testp>=threshold).astype(int)}).to_csv(a/'test_predictions.csv',index=False)
    plt.figure(figsize=(8,4)); plt.bar(range(len(trials)),[r['cv_average_precision'] for r in trials],color=['#16918a' if r['trial_id']==chosen['trial_id'] else '#8ca7b8' for r in trials]); plt.xticks(range(len(trials)),[r['trial_id'].replace('hist_gradient_boosting','HGB').replace('random_forest','RF').replace('logistic','LR') for r in trials],rotation=45,ha='right'); plt.ylabel('Mean CV average precision'); plt.ylim(0,1); plt.tight_layout(); plt.savefig(a/'tuning.png',dpi=150); plt.close()
    plt.figure(figsize=(6,4)); precision,recall,_=precision_recall_curve(y.iloc[te],testp); plt.plot(recall,precision,label=f'Model AP={metrics["average_precision"]:.3f}',color='#087e83'); plt.axhline(y.iloc[te].mean(),linestyle='--',color='gray',label='Test prevalence'); plt.xlabel('Recall');plt.ylabel('Precision');plt.legend();plt.tight_layout();plt.savefig(a/'precision_recall.png',dpi=150);plt.close()
    plt.figure(figsize=(5,4)); cm=np.array(metrics['confusion_matrix']); plt.imshow(cm,cmap='Blues');plt.xticks([0,1],['No review','Review']);plt.yticks([0,1],['No review','Review']);plt.xlabel('Predicted');plt.ylabel('Actual');
    for i in range(2):
        for j in range(2): plt.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=15)
    plt.tight_layout();plt.savefig(a/'confusion_matrix.png',dpi=150);plt.close()
    print(json.dumps(manifest,indent=2)); return manifest
if __name__=='__main__': run()
