# Run locally

1. Python 3.10+. From `backend/`:
   python -m venv venv ; source venv/bin/activate   (Windows: venv\Scripts\activate)
   pip install -r requirements.txt
2. Train models (needs internet, a few minutes for 40 stocks), from `backend/`:
   python scripts/train_models.py            # or: python scripts/train_models.py HBL TRG FFC
   Prints validation Brier vs baseline per stock; saves backend/artifacts/<TICKER>.pkl
3. Start API (from `backend/`):  python api/app.py      -> http://localhost:5000/api/health
4. Start UI (from `frontend/`):  python -m http.server http://localhost:8000 8000  -> 
5. Tests (from `backend/`):      python tests/test_pipeline.py
6. Walk-forward backtest:        python scripts/backtest.py HBL TRG FFC

Retrain weekly/monthly. Tune thresholds in backend/core/config.py on validation data only.
Educational model output, not financial advice.
