import os, json
from pathlib import Path
import pandas as pd
import requests
import streamlit as st

API=os.getenv('API_URL','http://localhost:8000').rstrip('/')
ROOT=Path(__file__).resolve().parents[1]
st.set_page_config(page_title='TaxFlow | Review triage',page_icon='📋',layout='wide')
st.title('TaxFlow Solutions | Payment review triage')
st.caption('Automate · Comply · Relax — educational ML deployment prototype')
st.warning('Synthetic training data. Scores are illustrative, not legal advice, tax rates, compliance decisions or payment approvals.')
review, experiments, about=st.tabs(['Payment review','Experiments','About'])
with review:
    st.markdown('Enter a fictional payment to request inference from the REST API.')
    preset=st.radio('Example', ['Higher review signal','Lower review signal'],horizontal=True)
    hi=preset=='Higher review signal'
    with st.form('payment_'+str(hi)):
        a,b=st.columns(2)
        with a:
            amount=st.number_input('Amount (EUR)',min_value=1.,max_value=1_000_000.,value=50000. if hi else 3000.,step=100.)
            typ=st.selectbox('Payment type',['services','royalties','interest','other'],index=1 if hi else 0)
            cross=st.checkbox('Cross-border payment',value=hi)
            cert=st.selectbox('Certificate of residence status',['valid','missing','expired','not_applicable'],index=1 if hi else 3)
            contract=st.checkbox('Contract complete',value=not hi)
        with b:
            vendor=st.checkbox('Vendor data complete',value=not hi)
            age=st.number_input('Vendor age (days)',0,3650,30 if hi else 1500)
            exceptions=st.number_input('Previous exceptions',0,20,3 if hi else 0)
            days=st.number_input('Days until payment',0,90,3 if hi else 30)
        submitted=st.form_submit_button('Assess review priority',type='primary')
    if submitted:
        payload=dict(amount_eur=amount,payment_type=typ,cross_border=cross,certificate_status=cert,contract_complete=contract,vendor_data_complete=vendor,vendor_age_days=age,previous_exceptions=exceptions,days_to_payment=days)
        try:
            r=requests.post(API+'/predict',json=payload,timeout=10); r.raise_for_status(); result=r.json()
            st.metric('Estimated review probability',f"{result['review_probability']:.1%}")
            st.progress(result['review_probability'])
            if result['recommendation']=='manual_review': st.warning('Prioritize for human review')
            else: st.info('Standard review queue — not automatically approved')
            st.caption(f"Threshold {result['threshold']:.0%} · Model {result['model_version']}")
            st.markdown('**Observed input flags (not model explanations)**')
            for flag in result['observed_flags']: st.write('• '+flag)
            if not result['observed_flags']: st.write('No predefined flags triggered.')
            with st.expander('API request and response'):
                st.json(payload); st.json(result)
        except (requests.RequestException,ValueError,KeyError) as e:
            st.error(f'API request failed. Check the backend service. ({e})')
with experiments:
    try:
        m=requests.get(API+'/model-info',timeout=5); m.raise_for_status(); m=m.json()
        st.subheader('Held-out synthetic test set')
        cols=st.columns(3)
        for c,(label,key) in zip(cols,[('Average precision','average_precision'),('Recall','recall'),('Precision','precision')]): c.metric(label,f"{m['test'][key]:.3f}")
        st.caption(f"Selected model: {m['selected_model']} · Test n={m['splits']['test']}")
        rows={k:m[k] for k in ['test','baseline_prior','baseline_heuristic']}
        st.dataframe(pd.DataFrame(rows).T[['average_precision','precision','recall','f2','review_rate']],use_container_width=True)
        trials=pd.DataFrame(json.loads((ROOT/'artifacts'/'trials.json').read_text()))
        st.subheader('Hyperparameter tuning (3-fold training CV)')
        st.bar_chart(trials.set_index('trial_id')['cv_average_precision'])
        st.dataframe(trials[['trial_id','parameters','cv_average_precision','cv_ap_std']],use_container_width=True)
        st.image(str(ROOT/'artifacts'/'precision_recall.png')); st.image(str(ROOT/'artifacts'/'confusion_matrix.png'))
        st.markdown('[Open MLflow tracking dashboard](http://localhost:5000) (local Docker setup)')
        with st.expander('Version manifest'): st.json(m)
    except (requests.RequestException,ValueError,KeyError,OSError) as e: st.error(f'Could not load experiment results: {e}')
with about:
    st.markdown('''### Scope
This prototype supports prioritization of human review for fictional accounts-payable records. It does not interpret treaties or calculate withholding tax. No real personal or business data is used.

### Architecture
Streamlit sends JSON to FastAPI. The API validates input, loads a versioned scikit-learn pipeline, and returns a probability and queue recommendation. MLflow stores reproducible experiment records. Docker Compose provisions the services.

### Limitations
Synthetic labels encode assumed relationships; results do not establish effectiveness in real operations. Human review, real labeled data, legal expertise, security controls and ongoing monitoring are needed before production use.''')
