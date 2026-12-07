import joblib
import pandas as pd
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "random_forest.pkl"

model = joblib.load(MODEL_PATH)

sample = pd.DataFrame(
    [[30, 40, 50]],
    columns=["temperature", "vibration", "pressure"],
)
result = model.predict(sample)

print(result)