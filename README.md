# EcoSort — Waste Recognition and Sorting Assistant

**Martin Habash** · ITAI 1378 Computer Vision and AI · Final Project (The Build) · Tier 1 · individual

Take a photo of one piece of waste, upload it, and EcoSort tells you what material it is (cardboard, glass, metal, paper, plastic or trash), how sure it is, and a basic tip for which bin it goes in.

**Demo video:** _ADD YOUR YOUTUBE (UNLISTED) LINK HERE_
**Slides:** [`docs/presentation.pdf`](docs/presentation.pdf) ([PowerPoint](docs/presentation.pptx))
**Blueprint (midterm):** [`docs/blueprint_proposal.pdf`](docs/blueprint_proposal.pdf)

## Results at a glance

Measured once on 380 held-out test images the model never saw during training or tuning.

| Metric | Blueprint target | Achieved |
|---|---|---|
| Test accuracy | ≥ 85% | **83.2%** (missed by 1.8 points) |
| Time per image | < 2 s | **0.09 s** model only (CPU) · 0.5–0.9 s in the app |

Biggest weakness: the **trash** class (only 5 of 20 found). Shiny or crinkled items like chip bags and candy wrappers get called **metal**, often with 99% confidence. Full analysis in [`results/README.md`](results/README.md).

## How it works

```
photo  →  fix phone rotation, resize to 224×224  →  MobileNetV2 (ImageNet weights, top layers fine-tuned)
       →  global average pooling → dropout 0.3 → dense softmax (6)  →  label + confidence + sorting tip
                                                                      (warning if confidence < 60%)
```

- **Model:** MobileNetV2 from Keras Applications, pretrained on ImageNet, with a new 6-class head.
- **Training, stage 1:** base frozen, only the head trains. 10 epochs, Adam, learning rate 1e-3.
- **Training, stage 2:** layers 80 and up of the base unfrozen, 15 epochs, learning rate 1e-4. The epoch with the best validation accuracy is kept.
- **Augmentation (training only):** flips, rotation ±15%, zoom ±15%, brightness and contrast ±20%.
- **Framework:** Python, TensorFlow/Keras 2.21, scikit-learn for the split and metrics, Streamlit for the app.
- **Hardware used:** CPU only (2 cores). Stage 1 takes about 35 s per epoch, stage 2 about 70 s per epoch.

## Data

[TrashNet](https://github.com/garythung/trashnet) (Thung & Yang, Stanford CS 229, 2016, MIT License): 2,527 photos, 512 × 384, one item on a white posterboard. Labels come from the folder names. No images are stored in this repo; see [`data/README.md`](data/README.md) for how to download them.

| Split | Images | cardboard | glass | metal | paper | plastic | trash |
|---|---|---|---|---|---|---|---|
| train (70%) | 1,768 | 282 | 350 | 287 | 416 | 337 | 96 |
| validation (15%) | 379 | 61 | 75 | 61 | 89 | 72 | 21 |
| test (15%) | 380 | 60 | 76 | 62 | 89 | 73 | 20 |

Stratified, seed 42. The exact file lists are in `data/splits/`, so every report uses the same test images.

## What changed from the Blueprint

| Blueprint | Build | Why |
|---|---|---|
| Fine-tuning "maybe later" | Fine-tuning done, two runs compared | Frozen base alone stopped at about 83% validation accuracy |
| Streamlit "if feasible" | Streamlit app built | Done in time; the notebook is still there as a backup demo |
| Colab | Trained on a CPU machine; the notebook also runs in Colab | Training on CPU was fast enough (about 25 min per run) |
| Only a model output | Added a "not sure" warning under 60% confidence and EXIF rotation fix | Phone photos are often stored sideways; low-confidence answers should not look certain |

Everything else (dataset, model, 6 classes, 70/15/15 split, metrics) stayed as planned.

## Run it

```bash
git clone https://github.com/martinhabash/ecosort-computer-vision.git
cd ecosort-computer-vision
pip install -r requirements.txt

# the trained model is already in models/, so the app works right away
streamlit run app.py

# predict from the command line
python src/predict.py my_photo.jpg
```

To retrain from scratch, download TrashNet into `data/raw/` (see `data/README.md`), then:

```bash
python src/make_split.py          # same split every time (seed 42)
python src/train.py --run run2    # about 25 min on CPU
python src/evaluate.py --run run2 # test set, once
```

Or open [`notebooks/EcoSort_demo.ipynb`](notebooks/EcoSort_demo.ipynb) in Google Colab and run the cells from top to bottom.

## Repository

```
├── app.py                      Streamlit upload page
├── src/
│   ├── config.py               paths, classes, sorting tips
│   ├── make_split.py           70/15/15 stratified split
│   ├── data.py                 tf.data loading
│   ├── train.py                two-stage training
│   ├── choose_model.py         picks the run with the best validation accuracy
│   ├── evaluate.py             test-set metrics, charts, failure cases
│   └── predict.py              one photo → label, confidence
├── demo_photos/                3 test photos used in the demo video
├── notebooks/EcoSort_demo.ipynb
├── models/ecosort_mobilenetv2.keras   final model (run 2)
├── data/README.md, data/splits/       dataset notes and split file lists
├── results/                    metrics, charts, screenshots, training logs
├── docs/
│   ├── presentation.pdf / .pptx  final slides
│   ├── AI_usage_log.md
│   ├── blueprint_proposal.pdf  midterm slides
│   └── blueprint_README.md     midterm README, kept for comparison
└── requirements.txt
```

## Limits

EcoSort is for learning and a first guess only. It was trained on clean photos with a white background, so photos with a busy background or bad light do worse. The labels describe material, not whether your city accepts the item. Always check local recycling rules.

## Credits

- Thung, G., & Yang, M. (2016). *Classification of Trash for Recyclability Status.* Stanford CS 229. Dataset: https://github.com/garythung/trashnet
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR.
- AI assistance is documented in [`docs/AI_usage_log.md`](docs/AI_usage_log.md).
