"""
config.py - every tunable number lives here (no magic numbers elsewhere).
Tune the signal / CSP values on VALIDATION data only, never on test data.
"""
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # backend/
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")
RESULTS_DIR = os.path.join(os.path.dirname(BASE_DIR), "reports", "results")

# ---- data / split ---------------------------------------------------------
HISTORY_PERIOD = "5y"          # history used for TRAINING
LIVE_PERIOD = "1y"             # history used for daily prediction
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15   # remaining 15% = test
HORIZON = 5                    # trading days; mu and sigma are on this horizon

# ---- HMM ------------------------------------------------------------------
HMM_STATES, HMM_SYMBOLS = 3, 5
HMM_ITER, HMM_RESTARTS = 60, 3
REGIME_NAMES = ("Bear", "Sideways", "Bull")
REGIME_MIN_BELIEF = 0.60       # below this the regime is "Uncertain"

# ---- CSP (single-stock trust rules) ---------------------------------------
MIN_ROWS = 500                 # min history rows required for model training
CSP_MIN_ROWS = 300             # min history rows for CSP signal eligibility
REGIME_WINDOW = 20             # look at the last 20 days of the Viterbi path

# ---- signal mapper --------------------------------------------------------
BUY_P_UP = 0.60
SELL_P_UP = 0.40

# ---- model lifecycle ------------------------------------------------------
MODEL_MAX_AGE_DAYS = 30
CACHE_TTL_SEC = 15 * 60
AUTO_TRAIN_SINGLE = True       # single-stock page trains a missing model on demand
SCAN_WORKERS = 8

# ---- portfolio risk tolerance --------------------------------------------
# cap          : max weight of one stock (LP bound)
# risk_factor  : LP risk limit = factor * median 5-day sigma of the candidates
#                (sum w_i*sigma_i <= limit; smaller = more cash)
# max_names    : max stocks (CSP)   per_sector : max stocks per sector (CSP)
RISK_PROFILES = {
    "conservative": dict(cap=0.20, risk_factor=0.60, max_names=7, per_sector=2,
                         signals=("BUY",), min_p_up=0.55, avoid_bear=True,
                         min_n=12, regime_max_switches=9, regime_min_run=3),
    "moderate":     dict(cap=0.30, risk_factor=0.90, max_names=5, per_sector=2,
                         signals=("BUY", "HOLD"), min_p_up=0.45, avoid_bear=True,
                         min_n=10, regime_max_switches=11, regime_min_run=2),
    "aggressive":   dict(cap=0.45, risk_factor=1.30, max_names=4, per_sector=3,
                         signals=("BUY", "HOLD"), min_p_up=0.40, avoid_bear=False,
                         min_n=8, regime_max_switches=13, regime_min_run=1),
}

SECTORS = {
    "HBL": "Banks", "MCB": "Banks", "UBL": "Banks", "MEBL": "Banks", "NBP": "Banks",
    "BAFL": "Banks", "ABL": "Banks",
    "OGDC": "Energy", "PPL": "Energy", "POL": "Energy", "MARI": "Energy",
    "SNGP": "Energy", "PSO": "Energy", "SHEL": "Energy", "APL": "Energy",
    "HASCOL": "Energy", "BYCO": "Energy",
    "HUBC": "Power", "KAPCO": "Power", "KEL": "Power",
    "ENGRO": "Fertilizer", "FFC": "Fertilizer", "EFERT": "Fertilizer", "FFBL": "Fertilizer",
    "LUCK": "Cement", "DGKC": "Cement", "MLCF": "Cement", "FCCL": "Cement",
    "CHCC": "Cement", "PIOC": "Cement",
    "TRG": "Technology", "SYS": "Technology", "NML": "Textile", "PTC": "Telecom",
    "ICI": "Chemicals", "DAWH": "Food", "COLG": "Consumer", "NESTLE": "Consumer",
    "FHAM": "Consumer", "PAEL": "Engineering", "SEARL": "Pharma",
}
def sector_of(ticker):
    return SECTORS.get(ticker.upper(), "Other")
