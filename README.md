# EcoSort: which bin does it go in?

Martin Habash, ITAI 1378 Computer Vision and AI, Final Project (The Build). Tier 1, individual.

Upload a photo of one piece of waste. EcoSort tells you the material (cardboard, glass, metal, paper, plastic or trash), how sure it is, which part of the photo it looked at, a tip for the right bin, and how much money the same items would pay back in a state with a bottle deposit.

Demo video (4.5 min, narrated): https://youtu.be/sl8S6NqZEqM (copy in [docs/EcoSort_demo_video.mp4](docs/EcoSort_demo_video.mp4))

Recorded presentation (10 min): https://youtu.be/HzaYoaIk5Xg

Slides: [docs/presentation.pdf](docs/presentation.pdf) ([PowerPoint](docs/presentation.pptx))

Blueprint (midterm): [docs/blueprint_proposal.pdf](docs/blueprint_proposal.pdf)

![EcoSort app](results/app_screenshot_correct.jpg)

## Results

I tested the final model one time, on 380 photos it never saw during training or tuning.

| Goal from my Blueprint | Target | Result |
|---|---|---|
| Accuracy on the test photos | 85% or more | 83.2%, missed by 1.8 points |
| Time per photo | under 2 s | 0.09 s for the model on a CPU, under 1 s in the app with the heat map |

The weak spot is trash: the model found only 5 of 20 trash photos. Shiny or crinkled things like chip bags and candy wrappers usually get called metal, often with 99% or more confidence. The full analysis is in [results/README.md](results/README.md).

## What the app does

The app has four tabs.

**Classify a photo.** Upload a photo or pick one of three demo items. The answer comes back as a sort ticket with the material, a Confident or Not sure stamp, the score for all six classes, and a bin tip. Next to your photo is a Grad-CAM heat map that shows which part of the photo pushed the answer. You can also pick your state and how many items you have, and the ticket shows the deposit refund. If the score is under 60% the app says Not sure. You can move that limit under Settings.

**Batch of photos.** Upload a pile of photos at once. You get a short summary, a count by material, a table with every photo, the total deposit refund, and a CSV download.

**Model results.** The test numbers above, a per-material table, the confusion matrix, the training curves and examples of photos the model got wrong.

**How it works.** A short explanation of the data, the model, the heat map and the cash back number, plus what the app can't do.

| Not sure (glass, 54%) | Confident mistake (trash called metal) |
|---|---|
| ![not sure](results/app_ticket_not_sure.png) | ![mistake](results/app_heatmap_fail_wrapper.png) |

In the second picture the heat map is red around the edge of the wrapper and the shiny folds, which is a good hint for why the model said metal.

## Cash back

Glass, plastic and metal items are usually bottles and cans, so the app multiplies the number of items by the deposit in the chosen state. Ten states have a deposit law: Connecticut, Michigan and Oregon pay 10 cents per container, and California, Hawaii, Iowa, Maine, Massachusetts, New York and Vermont pay 5 cents (California and some others pay more for big bottles). Texas has no deposit law, so in Houston the refund is $0. Not every drink container is covered, and the amounts can change, so this is an estimate.

## How the model works

```
photo -> fix phone rotation, resize to 224x224 -> MobileNetV2 (ImageNet weights, top layers fine-tuned)
      -> global average pooling -> dropout 0.3 -> dense softmax (6) -> label, confidence, bin tip
      -> Grad-CAM on the last convolution layer -> heat map
```

- Model: MobileNetV2 from Keras Applications, pretrained on ImageNet, with a new 6-class head.
- Training stage 1: base frozen, only the head trains. 10 epochs, Adam, learning rate 1e-3.
- Training stage 2: layers 80 and up unfrozen, 15 epochs, learning rate 1e-4. The epoch with the best validation accuracy is kept.
- Augmentation during training: flips, rotation 15%, zoom 15%, brightness and contrast 20%.
- Heat map: Grad-CAM. The gradient of the predicted class score is taken with respect to the 7x7 feature maps of the last convolution block, averaged into one weight per map, and the weighted sum is stretched back over the photo (`src/gradcam.py`).
- Tools: Python, TensorFlow/Keras, scikit-learn, Streamlit. Trained on a CPU, about 25 minutes per run.

## Data

[TrashNet](https://github.com/garythung/trashnet) (Thung and Yang, Stanford CS 229, 2016, MIT License): 2,527 photos, 512 x 384, one item on a white board. The label is the folder name. The images are not stored in this repo; [data/README.md](data/README.md) explains how to download them.

| Split | Images | cardboard | glass | metal | paper | plastic | trash |
|---|---|---|---|---|---|---|---|
| train (70%) | 1,768 | 282 | 350 | 287 | 416 | 337 | 96 |
| validation (15%) | 379 | 61 | 75 | 61 | 89 | 72 | 21 |
| test (15%) | 380 | 60 | 76 | 62 | 89 | 73 | 20 |

Stratified split with seed 42. The file lists are in `data/splits/`, so every report uses the same test photos.

## What changed from the Blueprint

| Blueprint | Build | Why |
|---|---|---|
| Fine-tuning "maybe later" | Fine-tuning done, two runs compared | The frozen base alone stopped at about 83% on validation |
| Streamlit "if feasible" | Streamlit app with four tabs, live online | There was time, and a web page is easier to show than a notebook |
| Only a label and a score | Added Not sure warning, heat map, batch mode and deposit refund | Low scores should not look certain, and the heat map helps explain mistakes |
| Colab | Trained on a CPU machine; the notebook still runs in Colab | CPU training was fast enough |

The dataset, model, six classes, split and metrics stayed as planned.

## Run it

```bash
git clone https://github.com/martinhabash/ecosort-computer-vision.git
cd ecosort-computer-vision
pip install -r requirements.txt

# the trained model is already in models/, so the app works right away
streamlit run app.py

# or predict from the command line
python src/predict.py my_photo.jpg
```

To train again from scratch, download TrashNet into `data/raw/` (see `data/README.md`), then:

```bash
python src/make_split.py          # same split every time (seed 42)
python src/train.py --run run2    # about 25 min on CPU
python src/evaluate.py --run run2 # test set, one time
```

You can also open [notebooks/EcoSort_demo.ipynb](notebooks/EcoSort_demo.ipynb) in Google Colab and run the cells from top to bottom.

## Files

```
app.py                          the Streamlit app
src/config.py                   paths, classes, sorting tips
src/make_split.py               70/15/15 stratified split
src/data.py                     tf.data loading
src/train.py                    two-stage training
src/choose_model.py             picks the run with the best validation accuracy
src/evaluate.py                 test metrics, charts, failure cases
src/predict.py                  one photo -> label and confidence
src/gradcam.py                  heat map
assets/hero.jpg                 header photo
demo_photos/                    the 3 photos used in the demo video
notebooks/EcoSort_demo.ipynb
models/ecosort_mobilenetv2.keras   final model (run 2)
data/README.md, data/splits/    dataset notes and split lists
results/                        metrics, charts, screenshots, training logs
docs/                           slides, AI usage log, Blueprint
requirements.txt
```

## Limits

EcoSort is a first guess, for learning. It was trained on clean photos with a white background, so busy backgrounds and bad light make it worse. It only knows six materials. The labels describe the material, not whether your city takes the item, so check your local rules.

## Credits

- Thung, G., and Yang, M. (2016). Classification of Trash for Recyclability Status. Stanford CS 229. https://github.com/garythung/trashnet
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., and Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV.
- Header photo: crushed can bales, Greenville (NC) Public Works recycling sorting facility, Wikimedia Commons, public domain.
- Deposit amounts: the state bottle bill laws (Connecticut DEEP, Container Recycling Institute).
- AI tools I used are listed in [docs/AI_usage_log.md](docs/AI_usage_log.md).
