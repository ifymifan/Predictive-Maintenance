import joblib
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CLEAN_DATA = DATA_DIR / "clean.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "random_forest.pkl"


if not CLEAN_DATA.exists():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "temperature": [20 + i % 40 for i in range(200)],
            "vibration": [10 + i % 50 for i in range(200)],
            "pressure": [30 + i % 60 for i in range(200)],
        }
    )
    df["failure"] = (
        (df["temperature"] > 55)
        | (df["vibration"] > 55)
        | (df["pressure"] > 85)
    ).astype(int)
    df.to_csv(CLEAN_DATA, index=False)
else:
    df = pd.read_csv(CLEAN_DATA)

X = df.drop(columns=["failure"])
y = df["failure"]

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
