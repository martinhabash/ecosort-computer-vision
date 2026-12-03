"""Pick the final model by VALIDATION accuracy (never by test accuracy)
and copy it to models/ecosort_mobilenetv2.keras, the file the app uses.

Run:  python src/choose_model.py run1 run2
"""

import json
import shutil
import sys

from config import MODEL_DIR, RESULTS_DIR

best_run, best_val = None, -1
lines = ["| Run | Best validation accuracy | Epoch |", "|---|---|---|"]
for run in sys.argv[1:]:
    h = json.load(open(RESULTS_DIR / f"training_history_{run}.json"))
    val = max(h["val_accuracy"])
    epoch = h["val_accuracy"].index(val) + 1
    lines.append(f"| {run} | {val:.1%} | {epoch} |")
    print(f"{run}: best val accuracy {val:.4f} at epoch {epoch}")
    if val > best_val:
        best_run, best_val = run, val

shutil.copy(MODEL_DIR / f"ecosort_{best_run}.keras", MODEL_DIR / "ecosort_mobilenetv2.keras")
lines.append(f"\nChosen: **{best_run}** (copied to models/ecosort_mobilenetv2.keras)")
(RESULTS_DIR / "run_comparison.md").write_text("\n".join(lines) + "\n")
print("Chosen:", best_run)
