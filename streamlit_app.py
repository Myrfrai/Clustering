import streamlit as st
import joblib
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model_and_scaler():
    kmeans = joblib.load(BASE_DIR / "kmeans_model.joblib")
    scaler = joblib.load(BASE_DIR / "scaler.joblib")
    normalizer = joblib.load(BASE_DIR / "normalizer.joblib")
    pca = joblib.load(BASE_DIR / "pca.joblib")
    return kmeans, scaler, normalizer, pca

kmeans_model, scaler, normalizer, pca = load_model_and_scaler()

st.title("Clustering of credit clients")
st.write("Enter the new client's details to determine which cluster it belongs to.")

with st.form("client_form"):
    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        balance = st.number_input(
            "Balance", value=0.0, format="%.2f",
            min_value=0.0, help="Current balance on the card"
        )
        balance_freq = st.slider(
            "Balance Frequency", 0.0, 1.0, 0.0, 0.01,
            help="How often the balance is non-zero (0-1)"
        )
        purchases = st.number_input(
            "Purchases", value=0.0, format="%.2f", min_value=0.0
        )
        purchases_trx = st.number_input(
            "Purchases Transactions", value=0, step=1, min_value=0
        )

    with col2:
        oneoff = st.number_input(
            "One-off Purchases", value=0.0, format="%.2f", min_value=0.0
        )
        installments_purchases = st.number_input(
            "Installments Purchases", value=0.0, format="%.2f", min_value=0.0
        )
        purchases_freq = st.slider(
            "Purchases Frequency", 0.0, 1.0, 0.0, 0.01,
            help="How often purchases occur (0-1)"
        )
        purchases_installment_freq = st.slider(
            "Purchases Installments Frequency", 0.0, 1.0, 0.0, 0.01
        )

    with col3:
        cash_advance = st.number_input(
            "Cash Advance", value=0.0, format="%.2f", min_value=0.0
        )
        cash_advance_freq = st.slider(
            "Cash Advance Frequency", 0.0, 1.0, 0.0, 0.01
        )
        cash_advance_trx = st.number_input(
            "Cash Advance Transactions", value=0, step=1, min_value=0
        )
        credit_limit = st.number_input(
            "Credit Limit", value=0.0, format="%.2f", min_value=0.0,
            help="Maximum credit limit"
        )

    col4, col5, col6 = st.columns(3)
    with col4:
        payments = st.number_input(
            "Payments", value=0.0, format="%.2f", min_value=0.0
        )
        min_payments = st.number_input(
            "Minimum Payments", value=0.0, format="%.2f", min_value=0.0
        )
    with col5:
        prc_full_payment = st.slider(
            "Percent Of Full Payment", 0.0, 1.0, 0.0, 0.01,
            help="Fraction of full payments (0-1)"
        )
        tenure = st.number_input(
            "Tenure (months)", value=12, step=1, min_value=0
        )
    with col6:
        oneoff_purchases_freq = st.slider(
            "One-off Purchases Frequency", 0.0, 1.0, 0.0, 0.01
        )

    submitted = st.form_submit_button("Define a cluster")

if submitted:
    user_data = pd.DataFrame([[ 
    balance, balance_freq, purchases, oneoff, 
    installments_purchases, cash_advance, purchases_freq,
    oneoff_purchases_freq, purchases_installment_freq,
    cash_advance_freq, cash_advance_trx, purchases_trx, 
    credit_limit, payments, min_payments, 
    prc_full_payment, tenure
    ]], columns=[
    'BALANCE', 'BALANCE_FREQUENCY', 'PURCHASES', 'ONEOFF_PURCHASES', 
    'INSTALLMENTS_PURCHASES', 'CASH_ADVANCE', 'PURCHASES_FREQUENCY',
    'ONEOFF_PURCHASES_FREQUENCY', 'PURCHASES_INSTALLMENTS_FREQUENCY',
    'CASH_ADVANCE_FREQUENCY', 'CASH_ADVANCE_TRX', 'PURCHASES_TRX',
    'CREDIT_LIMIT', 'PAYMENTS', 'MINIMUM_PAYMENTS', 
    'PRC_FULL_PAYMENT', 'TENURE'
    ])

    range_columns = [
        'BALANCE', 'PURCHASES', 'ONEOFF_PURCHASES',
        'INSTALLMENTS_PURCHASES', 'CASH_ADVANCE', 'CREDIT_LIMIT',
        'PAYMENTS', 'MINIMUM_PAYMENTS'
    ]
    bins = [-float('inf'), 0, 500, 1000, 3000, 5000, 10000, float('inf')]
    labels = [0, 1, 2, 3, 4, 5, 6]

    for feature in range_columns:
        user_data[f'{feature}_RANGE'] = pd.cut(
            user_data[feature], bins=bins, labels=labels, right=True
        ).astype(float)

    scaled = scaler.transform(user_data)
    normed = normalizer.transform(scaled)
    reduced = pca.transform(normed)

    cluster = kmeans_model.predict(reduced)[0]

    st.success(f"The client is assigned to cluster {cluster}")

    if cluster == 0:
        st.info("Cluster 0: Cash-advance users with high balances and persistent revolving debt.")
    elif cluster == 1:
        st.info("Cluster 1: Active purchase customers with frequent transactions and relatively high repayments.")
    elif cluster == 2:
        st.info("Cluster 2: Low-balance customers with moderate and occasional card activity.")
    elif cluster == 3:
        st.info("Cluster 3: Inactive or low-engagement customers with limited card usage.")
    else:
        st.info("Cluster 4: Instalment-focused customers with frequent instalment purchases.")
