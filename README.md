Simple streamlit application that determines
which type of customer a person belongs to based on their banking data.

The application does the following:

1) You enter customer data (balance, limit, purchases, etc.)
2) The model processes them (scaling → normalization → PCA)
3) It determines the cluster using KMeans
4) It shows a cluster description: active, passive, or cash customer

Before running:
1) Install the required libraries:
pip install -r requirements.txt

2) Make sure the following files are in the same directory as streamlit_app.py:
kmeans_model.joblib  
scaler.joblib  
normalizer.joblib  
pca.joblib

3) Run the application:
streamlit run streamlit_app.py

A form will open in your browser — enter the data and get the result.
