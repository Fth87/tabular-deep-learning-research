"""Mirror the existing splits into one Stage 9 folder and package Kaggle input."""
from pathlib import Path
from shutil import copy2
from zipfile import ZIP_DEFLATED, ZipFile

STAGE = Path(__file__).resolve().parents[1]
DATA = STAGE / "dataset"
SPLITS = STAGE.parent / "5-augmentasi-latent" / "data"
ARCHIVE = STAGE / "tahap9_kaggle_4_dataset.zip"
SPLIT_FILES = ("manifest.json", "train_labeled.npz", "train_unlabeled.npz",
               "validation.npz", "test.npz")
RAW_FILES = (Path("wine_quality_red/winequality-red.csv"),
             Path("elevators_ssdkl/X.npy"), Path("elevators_ssdkl/y.npy"))


def main():
    split_paths = [
        Path(f"label_{percent:02}", dataset, name)
        for percent in (1, 10, 30)
        for dataset in ("nhanes", "superconductivity")
        for name in SPLIT_FILES
    ]
    for relative in split_paths:
        copied = DATA / relative
        copied.parent.mkdir(parents=True, exist_ok=True)
        copy2(SPLITS / relative, copied)

    temporary = ARCHIVE.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
        for path in (*split_paths, *RAW_FILES):
            archive.write(DATA / path, path.as_posix())
    temporary.replace(ARCHIVE)
    print(ARCHIVE)


if __name__ == "__main__":
    main()
