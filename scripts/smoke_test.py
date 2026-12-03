"""Live integration check for a running Compose stack; standard library only."""
import json, urllib.request
payload=dict(amount_eur=50000,payment_type='royalties',cross_border=True,certificate_status='missing',contract_complete=False,vendor_data_complete=False,vendor_age_days=30,previous_exceptions=3,days_to_payment=3)
req=urllib.request.Request('http://localhost:8000/predict',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=10) as response:
    result=json.load(response); assert result['recommendation']=='manual_review'; print(result)
url='http://localhost:5000/api/2.0/mlflow/experiments/get-by-name?experiment_name=TaxFlow%20synthetic%20payment%20review'
with urllib.request.urlopen(url,timeout=10) as response: experiment=json.load(response)['experiment']['experiment_id']
req=urllib.request.Request('http://localhost:5000/api/2.0/mlflow/runs/search',data=json.dumps({'experiment_ids':[experiment],'max_results':100}).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=10) as response:
    runs=json.load(response)['runs']; assert sum(r['info']['status']=='FINISHED' for r in runs)>=16; print('MLflow completed runs:',len(runs))
