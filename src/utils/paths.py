from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # This will go up two levels to 'rewe-demand-forecasting/'

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
SHAP_DIR = ARTIFACTS_DIR / "shap"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

def ensure_dirs():
    """Create directories if they don't exist."""
    for d in [RAW_DIR, INTERIM_DIR, PROCESSED_DIR,
              MODELS_DIR, METRICS_DIR, SHAP_DIR,
              FIGURES_DIR, TABLES_DIR]:
        d.mkdir(parents=True, exist_ok=True)
