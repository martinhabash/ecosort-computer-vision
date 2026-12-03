# Results

All numbers below are from the **held-out test set**: 380 images (15% of TrashNet) that were never used for training or for choosing settings. The test set was evaluated once, after the final model was picked on validation accuracy.

## Against the Blueprint targets

| Metric | Blueprint target | Achieved | Met? |
|---|---|---|---|
| Test accuracy | ≥ 85% | **83.2%** (316 / 380) | No, 1.8 points short |
| Time per image (model only, file → answer) | < 2 s | **0.087 s** average, 0.123 s max (100 images, CPU only) | Yes |
| Time per image in the Streamlit app | < 2 s | 0.5 – 0.9 s (incl. upload and drawing the page) | Yes |

For comparison, the TrashNet authors report about 75% with their own CNN trained from scratch.

## Per class

| Class | Test images | Precision | Recall |
|---|---|---|---|
| cardboard | 60 | 0.96 | 0.83 |
| glass | 76 | 0.95 | 0.79 |
| metal | 62 | 0.62 | 0.98 |
| paper | 89 | 0.84 | 0.92 |
| plastic | 73 | 0.91 | 0.79 |
| trash | 20 | 1.00 | **0.25** |

![confusion matrix](confusion_matrix.png)

## What goes wrong

- **Trash is the weak class.** Only 5 of 20 trash images were found. Trash has the fewest training images (96) and is the most mixed class: wrappers, tissues, chip bags, foil.
- **"Metal" is where mistakes go.** 37 of the 64 errors were predicted as metal. Anything shiny or crinkled (candy wrappers, chip bags, crumpled magazine paper, glass with reflections) looks like metal to the model.
- **Confident mistakes.** 24 of the 64 wrong answers had 90% or higher confidence (see `failure_cases.png`). The app's "not sure" warning (below 60%) catches only 13 of the 64.
- **Overfitting after fine-tuning.** Training accuracy went to 98% while validation stayed around 84–86% (`training_curves.png`).

![failure cases](failure_cases.png)

## Two training runs

| Run | Fine-tuning | Best validation accuracy |
|---|---|---|
| run1 | layers 100+, learning rate 1e-5, 10 epochs | 83.9% |
| run2 (final) | layers 80+, learning rate 1e-4, 15 epochs | 86.0% |

Both runs share the same first stage (frozen base, 10 epochs). Run 2 was chosen on validation accuracy only. Logs: `train_log_run1.txt`, `train_log_run2.txt`.

## Files

| File | What it is |
|---|---|
| `test_metrics.json` | accuracy, per-class report, confusion matrix, timing |
| `test_predictions.csv` | every test image with true label, prediction, confidence |
| `confusion_matrix.png`, `training_curves.png`, `failure_cases.png` | charts |
| `app_screenshot_*.jpg` | the app with the three demo photos: one correct, one "Not sure", one confident mistake |
| `app_ticket_*.png`, `app_heatmap_*.png` | the result ticket and the Grad-CAM heat map for each demo photo |
| `app_batch.jpg`, `app_model_results.jpg` | the batch tab and the model results tab |
| `run_comparison.md`, `training_history_*.json`, `train_log_*.txt` | training records |
