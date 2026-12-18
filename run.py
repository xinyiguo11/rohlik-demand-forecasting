"""Run both experiments locally, fail fast on missing inputs or failed checks."""
import os
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent
RAW = Path(os.environ.get("ROHLIK_ROOT", BASE)) / "data/raw/rohlik"
FILES = ["calendar", "inventory", "sales_train", "sales_test", "test_weights"]

def main():
    missing = [f"{name}.csv" for name in FILES if not (RAW / f"{name}.csv").is_file()]
    if missing:
        raise SystemExit(f"Missing in {RAW}: {', '.join(missing)}. See data/README.md")
    for entry in ("run.py", "WholeWarehouse/warehouse.py", "WholeWarehouse/audit.py"):
        script = BASE / "Rohlik_Study" / entry
        print(f"Running {entry}", flush=True)
        subprocess.run([sys.executable, "-B", str(script)], cwd=script.parent, check=True)

if __name__ == "__main__":
    main()
