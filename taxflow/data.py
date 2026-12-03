"""Generate fictitious payment records; no real tax rules or taxpayer data."""
import numpy as np
import pandas as pd
DATASET_VERSION = 'synthetic-v1'
def generate(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    cross = rng.random(n) < .57
    cert = np.array([rng.choice(['valid','missing','expired'],p=[.65,.23,.12]) if c else rng.choice(['not_applicable','valid'],p=[.94,.06]) for c in cross])
    typ = rng.choice(['services','royalties','interest','other'],n,p=[.55,.18,.12,.15])
    amount = np.round(np.clip(rng.lognormal(8.7,1.35,n),1,1_000_000),2)
    contract = rng.random(n)<.83
    vendor = rng.random(n)<.86
    age = rng.integers(0,3651,n)
    exceptions = np.clip(rng.poisson(1.0,n),0,20)
    days = rng.integers(0,91,n)
    # Hypothetical triage signal, not a legal rule; noise mimics unobserved evidence.
    logit = (-3.15 + .85*cross + 1.65*(cert=='missing') + 1.35*(cert=='expired')
             + 1.25*(~contract) + 1.15*(~vendor) + .36*exceptions
             + .65*(age<120) + .7*(days<7) + .55*(typ=='royalties')
             + .45*(amount>30000) + .8*(cross & (~contract)) + rng.normal(0,.65,n))
    probability = 1/(1+np.exp(-logit))
    y = (rng.random(n)<probability).astype(int)
    return pd.DataFrame(dict(amount_eur=amount,payment_type=typ,cross_border=cross,
        certificate_status=cert,contract_complete=contract,vendor_data_complete=vendor,
        vendor_age_days=age,previous_exceptions=exceptions,days_to_payment=days,needs_review=y))
