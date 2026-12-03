# AI Usage Log, EcoSort

Martin Habash, ITAI 1378 Computer Vision and AI

| # | Tool | What I used it for | What I did myself |
|---|---|---|---|
| 1 | ChatGPT | Ideas for the project, and choosing the dataset (TrashNet) and model (MobileNetV2) for the Blueprint | Picked a Tier 1 project and checked the dataset myself (2,527 photos) |
| 2 | Claude | Help writing the data split and training code | Kept my Blueprint plan (70/15/15 split, two training stages) and checked the split counts and training log |
| 3 | Claude | Fixing errors and trying a second training run | Chose the best run with validation only, then tested one time: 83.2% |
| 4 | Claude | Help building the Streamlit app and the result charts | Tested the app with correct, unsure and wrong photos |
| 5 | Claude | Ideas for extras and how to make the app better: the Grad-CAM heat map, the bottle deposit cash back, the batch tab and a new design | Decided which extras to keep, checked the deposit amounts, and tested every tab |
| 6 | Claude | Wording and grammar for the README, slides and scripts | Changed the text into my own words and practiced the talk |

What I learned: transfer learning works with a small dataset, one accuracy number can hide a weak class (trash 25%), and the heat map showed me why shiny trash gets called metal.
