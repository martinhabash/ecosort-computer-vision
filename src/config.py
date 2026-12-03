# Settings shared by all EcoSort scripts.
# Change paths here if you run it somewhere else (Colab, laptop, ...).

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw" / "dataset-resized"
SPLIT_DIR = ROOT / "data" / "splits"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42

# Sorting hint shown next to each prediction. These are general tips only,
# local recycling rules are different from city to city.
SORTING_TIPS = {
    "cardboard": "Recycling bin. Flatten the box and keep it dry. Greasy pizza boxes usually go in trash or compost.",
    "glass": "Recycling bin (or a glass drop-off). Empty and rinse it. Broken glass and drinking glasses are usually NOT accepted.",
    "metal": "Recycling bin. Empty and rinse cans. Do not crush aerosol cans and make sure they are empty.",
    "paper": "Recycling bin. Keep it clean and dry. Paper towels, tissues and shredded paper often go in trash.",
    "plastic": "Check the number on the item. Bottles and jugs are widely accepted, bags and film usually are not.",
    "trash": "Landfill / general trash. If you are not sure, check your city's recycling guide.",
}

# Below this confidence the app tells the user it is not sure.
LOW_CONFIDENCE = 0.60
