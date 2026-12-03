"""Make the 70 / 15 / 15 train / val / test split.

The split is stratified (same class balance in every part) and uses a fixed
seed, so running it again gives the exact same files. The lists are saved as
CSV in data/splits/ so every report uses the same test images.

Run:  python src/make_split.py
"""

import csv

from sklearn.model_selection import train_test_split

from config import CLASSES, DATA_DIR, SEED, SPLIT_DIR


def main():
    paths, labels = [], []
    for label in CLASSES:
        for f in sorted((DATA_DIR / label).glob("*.jpg")):
            paths.append(f"{label}/{f.name}")
            labels.append(label)

    print("Total images:", len(paths))

    # first cut off 30%, then cut that 30% in half -> 15% val, 15% test
    train_p, rest_p, train_y, rest_y = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
    val_p, test_p, val_y, test_y = train_test_split(
        rest_p, rest_y, test_size=0.50, stratify=rest_y, random_state=SEED)

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, p, y in [("train", train_p, train_y), ("val", val_p, val_y), ("test", test_p, test_y)]:
        with open(SPLIT_DIR / f"{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["path", "label"])
            w.writerows(zip(p, y))
        counts = {c: y.count(c) for c in CLASSES}
        print(f"{name:5s} {len(p):5d}  {counts}")


if __name__ == "__main__":
    main()
