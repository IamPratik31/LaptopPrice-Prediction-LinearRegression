# LaptopPrice AI

A Streamlit laptop price predictor based on the original RCA Activity 01 notebook and its matching 150-row laptop dataset. The original multiple linear regression pipeline (one-hot brand encoding and numeric features) is trained at application startup and cached. No external API or model download is required.

## Features
- Interactive laptop price estimator (INR)
- Six specification inputs and downloadable estimates
- Test-set evaluation: R², MAE, MSE, RMSE and actual-vs-predicted scatter chart
- Dataset explorer with brand filtering, summary and CSV export

## Run locally (Python 3.12 recommended)

Open the extracted project folder in VS Code and run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository, for example `laptop-price-ai`.
2. Upload **all contents** of this folder (not just the ZIP), including the hidden `.streamlit` folder. Ensure `app.py`, `model.py`, `requirements.txt` and `laptop_price_dataset.csv` are at the repository root. If uploading through the browser doesn't include hidden files, create `.streamlit/config.toml` separately on GitHub.
3. Visit https://share.streamlit.io/ and sign in with GitHub.
4. Select **Create app**, then **Yup, I have an app**.
5. Select your repository, branch `main` and main file path `app.py`.
6. In Advanced settings, choose Python 3.12, then deploy.
7. Share the resulting `streamlit.app` URL.

## Model validation

Original notebook and reproduced metrics (80:20 split, random state 42):

| Metric | Value |
|---|---:|
| R² | 0.8767 |
| MAE | ₹4,458.47 |
| MSE | 28,374,924.10 ₹² |
| RMSE | ₹5,326.81 |

The original example (HP, 16 GB RAM, 512 GB SSD, Gen 12, 3.5 GHz, 2 GB graphics) predicts ₹70,490.62.

This is an academic model based on the supplied dataset, not a live market-price service. Predictions are estimates; configurations that differ from training patterns may be less reliable.

**Developer:** Pratik Laxman Chavan
