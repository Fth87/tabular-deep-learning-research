"""Build the Kaggle notebook for the native TabPFN fine-tuning pilot."""

import json

import buat_notebook as nb

nb.cell("markdown", """
    # Fine-tuning TabPFN 3.5 · tiga dataset

    Lampirkan dataset split tahap 7 dari `kaggle_data.zip`. Aktifkan **GPU** dan **Internet**,
    lalu klik **Run All**. Semua metode memakai checkpoint asli dan decoder bawaan sesuai tugas.

    | Metode | Parameter yang diperbarui |
    |---|---|
    | `tabpfn` | Tidak ada |
    | `head_only` | Decoder asli sesuai tugas |
    | `diagscale` | Skala query pada dua blok ICL terakhir |
    | `full` | Semua parameter TabPFN yang aktif untuk tugas tersebut |

    Training memakai label asli. Setiap episode membagi train berlabel menjadi konteks dan query
    untuk loss bawaan TabPFN. Checkpoint awal ikut dipertimbangkan. Pemilihan model memakai
    QWK terkalibrasi pada NHANES, Macro-F1 pada Pen Digits, dan MSE pada Superconductivity.

    | Mode | Fraksi label | Seed | Hasil |
    |---|---|---|---:|
    | `smoke` | 1% | 42 | 12 |
    | `pilot` | 1% | 42, 123, 456 | 36 |
    | `full` | 1%, 10%, 30% | 42, 123, 456 | 108 |

    ZIP terakhir berisi ringkasan, prediksi, dan histori validasi. Bobot hasil fine-tuning
    berada di memori selama run. Full memakai lebih banyak waktu, terutama pada Superconductivity 30%.
""")
nb.cell("code", """
    import hashlib
    import os
    import subprocess
    import sys
    from pathlib import Path
    from shutil import make_archive

    MODE = "smoke"  # smoke, pilot, full
    DATASETS = ["nhanes", "pendigits", "superconductivity"]
    DATA_DIR = ""  # kosong = cari split tahap 7 di /kaggle/input
    WEIGHT_PATH = ""  # opsional: checkpoint TabPFN 3.5 asli
    CHUNK = 256
    EPISODE_ROWS = 256
    LEARNING_RATE = 1e-5

    presets = {
        "smoke": ([1], [42], 2, 1, 2),
        "pilot": ([1], [42, 123, 456], 24, 4, 8),
        "full": ([1, 10, 30], [42, 123, 456], 24, 4, 8),
    }
    if MODE not in presets:
        raise ValueError("MODE harus smoke, pilot, atau full.")
    percents, seeds, epochs, val_every, estimators = presets[MODE]
    WORK = Path("/kaggle/working")
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Aktifkan GPU di Settings Kaggle.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn==10.2.0"], check=True)
""")
sources = ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_finetune.py")
for source in sources:
    nb.writefile(source)
nb.cell("code", """
    args = [
        "--datasets", *DATASETS, "--episode-rows", str(EPISODE_ROWS),
        "--percents", *map(str, percents), "--seeds", *map(str, seeds),
        "--epochs", str(epochs), "--val-every", str(val_every), "--estimators", str(estimators),
        "--learning-rate", str(LEARNING_RATE), "--chunk", str(CHUNK),
    ]
    if DATA_DIR:
        args.extend(("--data", DATA_DIR))
    if WEIGHT_PATH:
        args.extend(("--weights", WEIGHT_PATH))
    fingerprint = hashlib.sha256(repr(args).encode())
    for source in ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_finetune.py"):
        fingerprint.update((WORK / source).read_bytes())
    tag = fingerprint.hexdigest()[:10]
    OUT = WORK / f"tabpfn_finetune_{MODE}_{tag}"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
    subprocess.run([sys.executable, "-u", str(WORK / "tabpfn_finetune.py"),
                    "--out", str(OUT), *args], cwd=WORK, env=env, check=True)
""")
nb.cell("code", """
    from IPython.display import Markdown, display

    archive = make_archive(str(WORK / f"hasil_tabpfn_finetune_{MODE}_{tag}"), "zip", OUT)
    print(archive)
    display(Markdown((OUT / "ringkasan.md").read_text()))
""")
notebook = {"cells": nb.cells,
            "metadata": {"accelerator": "GPU", "kernelspec": {
                "display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "file_extension": ".py"}},
            "nbformat": 4, "nbformat_minor": 5}
path = nb.NOTEBOOKS / "kaggle_tabpfn_finetune.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
