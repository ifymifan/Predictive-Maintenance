import pandas as pd
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SOURCE = DATA_DIR / "sensor.csv"
DESTINATION = DATA_DIR / "clean.csv"

if not SOURCE.exists():
    raise FileNotFoundError(
        f"No sensor data found at {SOURCE}. Add sensor.csv before preprocessing."
    )

df = pd.read_csv(SOURCE)
df.dropna(inplace=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(DESTINATION, index=False)