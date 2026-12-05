"""Build the Kaggle notebook for the weighted-context Pen Digits pilot."""

import json

import buat_notebook as nb

nb.cell("markdown", """
    # Pen Digits 1% · TabPFN 3.5 dengan pseudo-label berbobot

    Tambahkan dataset split tahap 7 yang berisi `label_01/pendigits/` dari `kaggle_data.zip`.
    Aktifkan **GPU** dan **Internet**, lalu klik **Run All**. Notebook memakai checkpoint
    TabPFN 3.5 asli dan mengunduh checkpoint Kumo. Kedua model tetap beku.

    | Metode | Konteks atau pembanding |
    |---|---|
    | `tabpfn` | TabPFN 3.5 langsung |
    | `kumo` | Kumo Tabular langsung, ukuran Medium secara bawaan |
    | `weighted_label_only` | Wrapper WeightedPFN dengan checkpoint asli, hanya label asli |
    | `tabpfn_selection_flat` | Pseudo-label pilihan TabPFN, bobot seragam |
    | `consensus_flat` | Pseudo-label yang disetujui TabPFN dan Kumo, bobot seragam |
    | `consensus_weighted` | Pseudo-label konsensus yang sama, bobot mengikuti confidence konservatif |

    Dua metode seleksi memakai jumlah pseudo-label per kelas yang sama. Tiga varian SSL
    memakai total bobot pseudo-label yang sama. Label asli berbobot 1.
    Validasi dan test hanya dipakai untuk scoring. Mode `smoke` menghasilkan 6 hasil,
    mode `pilot` menghasilkan 18 hasil pada seed 42, 123, dan 456.
""")
nb.cell("code", """
    import hashlib
    import os
    import subprocess
    import sys
    from pathlib import Path
    from shutil import make_archive

    MODE = "pilot"  # smoke, pilot
    KUMO_SIZE = "medium"  # small, medium, large
    KUMO_ESTIMATORS = 8
    CHUNK = 256
    MIN_CONFIDENCE = 0.85
    PSEUDO_PER_LABEL = 3
    PSEUDO_MASS_RATIO = 0.5
    DATA_DIR = ""  # kosong = cari label_01/pendigits di /kaggle/input
    WEIGHT_PATH = ""  # opsional: path checkpoint TabPFN 3.5 asli

    modes = {"smoke": [42], "pilot": [42, 123, 456]}
    if MODE not in modes:
        raise ValueError("MODE harus smoke atau pilot.")

    WORK = Path("/kaggle/working")
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Aktifkan GPU di Settings Kaggle.")
    if tuple(map(int, torch.__version__.split("+")[0].split(".")[:2])) < (2, 7):
        raise RuntimeError("Gunakan image GPU Kaggle dengan PyTorch 2.7 atau lebih baru.")

    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "tabpfn==10.2.0", "structured-data-models==0.3.0"], check=True)
    # Kaggle's Python can create the venv without bootstrapping pip via ensurepip.
    WEIGHTED_ENV = Path("/tmp/tabpfn_weighted_kumo_920")
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages",
                    "--without-pip", str(WEIGHTED_ENV)], check=True)
    WEIGHTED_PY = WEIGHTED_ENV / "bin/python"
    WEIGHTED_SOURCE = "git+https://github.com/xiajunwen1007/WeightedPFN.git@9c9c4ba56c7ff766f63a1f832c779f4b5836ff90"
    subprocess.run([sys.executable, "-m", "pip", "--python", str(WEIGHTED_PY),
                    "install", "-q", WEIGHTED_SOURCE], check=True)
    installed = subprocess.check_output(
        [str(WEIGHTED_PY), "-c", "from importlib.metadata import version; print(version('tabpfn'))"],
        text=True,
    ).strip()
    if installed != "9.2.0":
        raise RuntimeError(f"Env WeightedPFN membaca tabpfn=={installed}, seharusnya 9.2.0.")
""")
sources = ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_weighted_kumo.py")
for source in sources:
    nb.writefile(source)
nb.cell("code", """
    args = [
        "--seeds", *map(str, modes[MODE]), "--kumo-size", KUMO_SIZE,
        "--kumo-estimators", str(KUMO_ESTIMATORS), "--chunk", str(CHUNK),
        "--min-confidence", str(MIN_CONFIDENCE), "--per-label", str(PSEUDO_PER_LABEL),
        "--mass-ratio", str(PSEUDO_MASS_RATIO),
    ]
    if DATA_DIR:
        args.extend(("--data", DATA_DIR))
    if WEIGHT_PATH:
        args.extend(("--weights", WEIGHT_PATH))

    fingerprint = hashlib.sha256(repr((args, WEIGHTED_SOURCE)).encode())
    for source in ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_weighted_kumo.py"):
        fingerprint.update((WORK / source).read_bytes())
    tag = fingerprint.hexdigest()[:10]
    OUT = WORK / f"weighted_kumo_{MODE}_{tag}"
    runner = str(WORK / "tabpfn_weighted_kumo.py")
    for python, phase in ((sys.executable, "teachers"), (str(WEIGHTED_PY), "weighted")):
        subprocess.run([python, "-u", runner, phase, "--out", str(OUT), *args], cwd=WORK, check=True)
""")
nb.cell("code", """
    from IPython.display import Markdown, display

    archive = make_archive(str(WORK / f"hasil_weighted_kumo_{MODE}_{tag}"), "zip", OUT)
    print(archive)
    display(Markdown((OUT / "ringkasan.md").read_text()))
""")
notebook = {"cells": nb.cells,
            "metadata": {"accelerator": "GPU", "kernelspec": {
                "display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "file_extension": ".py"}},
            "nbformat": 4, "nbformat_minor": 5}
path = nb.NOTEBOOKS / "kaggle_tabpfn_weighted_kumo.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
