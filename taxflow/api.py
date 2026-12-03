"""REST service for a trusted, bundled model. Never load user-uploaded joblib files."""
from contextlib import asynccontextmanager
from pathlib import Path
import hashlib, json
import joblib, pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel
from taxflow.schema import Payment, FEATURES
ROOT=Path(__file__).resolve().parents[1]

@asynccontextmanager
async def lifespan(app):
    p=ROOT/'artifacts'/'model.joblib'
    manifest=json.loads((ROOT/'artifacts'/'manifest.json').read_text())
    if hashlib.sha256(p.read_bytes()).hexdigest()!=manifest['model_sha256']:
        raise RuntimeError('Model checksum mismatch')
    app.state.model=joblib.load(p)
    app.state.manifest=manifest
    yield

app=FastAPI(title='TaxFlow Review Triage',version='1.0.0',description='Educational model trained on synthetic data. Not a tax decision.',lifespan=lifespan)
class Prediction(BaseModel):
    review_probability: float
    threshold: float
    recommendation: str
    model_version: str
    synthetic: bool = True
    observed_flags: list[str]
    disclaimer: str = 'Synthetic-data demonstration; never a tax determination or payment approval.'

@app.get('/health')
def health(request: Request):
    return {'status':'ok','model_version':request.app.state.manifest['model_version']}

@app.get('/model-info')
def model_info(request: Request):
    return request.app.state.manifest

@app.post('/predict', response_model=Prediction)
def predict(payment: Payment, request: Request):
    m=request.app.state.manifest
    p=float(request.app.state.model.predict_proba(pd.DataFrame([payment.model_dump()],columns=FEATURES))[0,1])
    flags=[]
    if payment.cross_border: flags.append('Cross-border payment')
    if payment.certificate_status in ('missing','expired'): flags.append('Certificate missing or expired')
    if not payment.contract_complete: flags.append('Contract documentation incomplete')
    if not payment.vendor_data_complete: flags.append('Vendor data incomplete')
    if payment.previous_exceptions: flags.append('Previous exceptions reported')
    if payment.days_to_payment<7: flags.append('Payment due within seven days')
    return Prediction(review_probability=p,threshold=m['threshold'],recommendation='manual_review' if p>=m['threshold'] else 'standard_queue',model_version=m['model_version'],observed_flags=flags)
