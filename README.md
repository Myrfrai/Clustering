# Credit Card Customer Clustering

This project groups credit card customers according to how they use their cards. The model is unsupervised: there are no predefined customer labels. Instead, K-Means finds groups with similar spending, cash-advance, payment, and credit-limit patterns.

The exploratory analysis is available in `notebooks/model_notebook.ipynb`. It includes distribution plots, an IQR-based outlier check, and a correlation heatmap.

## How the model works

The notebook follows this pipeline:

1. Load the credit card customer dataset.
2. Remove the customer identifier and fill missing numeric values with the median.
3. Add range features for the main monetary columns.
4. Standardize the features and normalize each observation.
5. Reduce the feature space with PCA while retaining 85% of the variance.
6. Fit K-Means with five clusters.

The resulting groups are interpreted as:

- **Cluster 0:** cash-advance users with high balances.
- **Cluster 1:** active customers with frequent purchases.
- **Cluster 2:** low-balance customers with moderate activity.
- **Cluster 3:** inactive or low-engagement customers.
- **Cluster 4:** customers who mainly use instalment purchases.

Cluster numbers are labels assigned by K-Means, so they do not have an inherent order.

## Streamlit app

The app provides a form for entering one customer's data and returns the cluster predicted by the saved model. It applies the same preprocessing steps as the notebook before making a prediction.

### Run locally

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start the application from the project root:

```bash
streamlit run streamlit_app.py
```

The app uses these saved files from the project directory:

- `kmeans_model.joblib`
- `scaler.joblib`
- `normalizer.joblib`
- `pca.joblib`

The original dataset is stored in `data/CC GENERAL.csv` and is used by the notebook during model development.
