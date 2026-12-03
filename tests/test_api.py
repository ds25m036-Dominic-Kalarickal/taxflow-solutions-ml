import json, hashlib
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from taxflow.api import app
from taxflow.data import generate
from taxflow.schema import FEATURES
ROOT=Path(__file__).resolve().parents[1]
LOW=dict(amount_eur=3000,payment_type='services',cross_border=False,certificate_status='not_applicable',contract_complete=True,vendor_data_complete=True,vendor_age_days=1500,previous_exceptions=0,days_to_payment=30)
HIGH=dict(amount_eur=50000,payment_type='royalties',cross_border=True,certificate_status='missing',contract_complete=False,vendor_data_complete=False,vendor_age_days=30,previous_exceptions=3,days_to_payment=3)
@pytest.fixture(scope='module')
def client():
    with TestClient(app) as c: yield c

def test_health(client): assert client.get('/health').json()['status']=='ok'
def test_metadata(client):
    r=client.get('/model-info'); assert r.status_code==200; assert r.json()['synthetic']; assert r.json()['features']==FEATURES

def test_inference(client):
    l=client.post('/predict',json=LOW); h=client.post('/predict',json=HIGH)
    assert l.status_code==h.status_code==200
    l,h=l.json(),h.json()
    assert 0<=l['review_probability']<h['review_probability']<=1
    assert l['recommendation']=='standard_queue'; assert h['recommendation']=='manual_review'
    for r in [l,h]: assert r['synthetic'] and r['model_version']; assert 'tax determination' in r['disclaimer']

@pytest.mark.parametrize('bad',[{'amount_eur':-1},{'payment_type':'invalid'},{'vendor_age_days':5000},{'previous_exceptions':-1},{'unknown':True},{'days_to_payment':91}])
def test_invalid(client,bad): assert client.post('/predict',json=LOW|bad).status_code==422

def test_missing(client): assert client.post('/predict',json={}).status_code==422

def test_versions():
    m=json.loads((ROOT/'artifacts/manifest.json').read_text())
    for p,k in [('artifacts/model.joblib','model_sha256'),('data/payments_synthetic.csv','dataset_sha256'),('data/splits.csv','split_sha256')]: assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==m[k]
    assert generate(20).equals(generate(20))

def test_split():
    import pandas as pd
    s=pd.read_csv(ROOT/'data/splits.csv'); assert s.row_id.is_unique; assert len(s)==6000; assert s.split.value_counts().to_dict()=={'train':3600,'validation':1200,'test':1200}
