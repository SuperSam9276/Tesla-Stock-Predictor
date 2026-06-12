# Tesla Stock Price Predictor — Streamlit App

Live demo of the SimpleRNN / LSTM models from `Tesla_Stock_Prediction.ipynb`.
The app fetches recent TSLA prices and predicts the next 1, 5, or 10-day
closing price using your trained model.

## 1. Folder structure

Before running or deploying, your project folder must look like this:

```
tesla-stock-app/
├── app.py
├── requirements.txt
├── data/
│   └── TSLA.csv                 <- same CSV used to train the models
└── models/
    ├── best_LSTM_h1.keras
    ├── best_LSTM_h5.keras
    ├── best_LSTM_h10.keras
    ├── best_SimpleRNN_h1.keras
    ├── best_SimpleRNN_h5.keras
    ├── best_SimpleRNN_h10.keras
    ├── best_LSTM_opt_h1.keras        (optional — from GridSearchCV step)
    ├── best_LSTM_opt_h5.keras
    ├── best_LSTM_opt_h10.keras
    ├── best_SimpleRNN_opt_h1.keras
    ├── best_SimpleRNN_opt_h5.keras
    └── best_SimpleRNN_opt_h10.keras
```

> **Where do these `.keras` files come from?**
> They're written automatically by the `ModelCheckpoint` callback in cell 22
> (default models, names like `best_LSTM_h1.keras`) and cell 38 (optimized
> models, names like `best_LSTM_opt_h1.keras`) of your notebook — they should
> already be sitting in the same folder where you ran the notebook. Copy
> whichever ones you have into `models/`. The app only *requires* at least
> one model per horizon; it works fine with just the default (non-optimized)
> set if that's all you have.

## 2. Run locally first (recommended)

```bash
cd tesla-stock-app

# create a virtual env (Python 3.11 recommended)
py -3.11 -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
streamlit run app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`).

Use the sidebar to switch between **LSTM / SimpleRNN**, toggle
**optimized weights**, and pick the **1 / 5 / 10-day** horizon.

### If `yfinance` can't fetch live data
The app automatically falls back to the tail of your bundled `data/TSLA.csv`
so it still works offline — you'll just see a "bundled TSLA.csv (offline
fallback)" note instead of "live (yfinance)".

## 3. Push to GitHub

```bash
git init
git add app.py requirements.txt data models README.md
git commit -m "Tesla stock prediction Streamlit app"
git branch -M main
git remote add origin https://github.com/<your-username>/tesla-stock-app.git
git push -u origin main
```

> **Model file sizes**: LSTM/SimpleRNN `.keras` checkpoints for this
> architecture (50 units, window=60) are typically a few MB each — well
> within GitHub's 100MB per-file limit, but check `git status`/file sizes
> before pushing. If GitHub LFS warnings appear, only push the model files
> you actually need (e.g. just the LSTM ones, since the notebook concludes
> LSTM outperforms SimpleRNN).

## 4. Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app**.
3. Select your repo, branch `main`, and main file path `app.py`.
4. Click **Deploy**.

The first deploy will take a few minutes (TensorFlow is a large dependency).
No secrets/API keys are needed — `yfinance` doesn't require authentication.

## 5. Notes & limitations

- **Scaler**: the app re-fits a `MinMaxScaler` on the full `Close` column of
  `data/TSLA.csv` at startup — identical to cell 18 in the notebook — so
  predictions are scaled/unscaled consistently with how the models were trained.
- **Live data**: pulled via `yfinance` (Yahoo Finance), refreshed every 30 minutes.
- Predictions are for **educational purposes only**, not financial advice.
