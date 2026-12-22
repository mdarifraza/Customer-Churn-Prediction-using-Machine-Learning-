import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "telco.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
SEED = 42
# Assumed business costs, change them for a real company
COST_MISSED_CHURNER = 500   # customer leaves and we did nothing
COST_WASTED_OFFER = 100     # offer sent to a customer who would stay

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("churn")
