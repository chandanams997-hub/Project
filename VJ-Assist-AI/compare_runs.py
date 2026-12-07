import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
file_path = BASE_DIR / "reports" / "experiments.json"

print("Checking experiment file:", file_path)

if not file_path.exists():
    print("ERROR: experiments.json not found")
else:
    with open(file_path, "r") as file:
        experiments = json.load(file)

    print("\n===== EXPERIMENT COMPARISON =====")
    print("Total training runs:", len(experiments))

    for run in experiments:
        print("\nRun ID:", run["run_id"])
        print("Algorithm:", run["algorithm"])
        print("Macro F1:", run["metrics"]["macro_f1"])

    if experiments:
        best_run = max(
            experiments,
            key=lambda run: run["metrics"]["macro_f1"]
        )
        print("\n===== BEST EXPERIMENT =====")
        print("Best Run ID:", best_run["run_id"])
        print("Best Macro F1:", best_run["metrics"]["macro_f1"])
