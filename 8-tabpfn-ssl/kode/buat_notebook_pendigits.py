"""Ekspor notebook Kaggle untuk TabPFN dan fitur lintasan Pen Digits."""

import json

import buat_notebook as nb

nb.cell("markdown", """
    # Pen Digits · TabPFN 3.5 dengan fitur lintasan dan seleksi pseudo-label

    Pasang **dataset split tahap 7** dari `kaggle_data.zip`, aktifkan **GPU** dan **Internet**,
    lalu klik **Run All**. Notebook mengunduh bobot dan tetap memakai TabPFN beku.

    | Metode | Fitur lintasan | Pseudo-label |
    |---|---|---|
    | TabPFN langsung | Tidak | Tidak |
    | Loop hard 1 putaran | Tidak | Semua baris dalam pool |
    | TabPFN + lintasan | Ya | Tidak |
    | TabPFN + seleksi | Tidak | Kedua prediksi setuju dan confidence keduanya ≥ 0,95 |
    | TabPFN + lintasan + seleksi | Ya | Baris terpilih yang sama |

    Mode bawaan **pilot** memakai 1% label dan seed **42, 123, 456** (15 hasil).
    Gunakan **smoke** untuk 5 hasil dari satu seed, atau **full** untuk 45 hasil pada 1%, 10%, dan 30%.
    Gunakan **Macro-F1 validasi** saat memilih metode. Unduh ZIP hasil dari sel terakhir.
""")
nb.cell("code", """
    import hashlib
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    from shutil import make_archive
    from zipfile import ZipFile

    MODE = "pilot"  # smoke, pilot, full
    MIN_CONFIDENCE = 0.95
    UNLABELED_PER_LABEL = 5
    MAX_UNLABELED = 5000
    DATA_DIR = ""  # kosong = cari split di /kaggle/input
    RESUME_ZIP = ""  # opsional: ZIP dari run dengan setting yang sama

    modes = {
        "smoke": ("1", "42"),
        "pilot": ("1", "42,123,456"),
        "full": ("1,10,30", "42,123,456"),
    }
    if MODE not in modes:
        raise ValueError(f"MODE {MODE!r} tidak dikenal. Pilih smoke, pilot, atau full.")
    percents, seeds = modes[MODE]
    WORK = Path("/kaggle/working")
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn==10.2.0"], check=True)
""")
source_files = ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_pendigits.py", "pendigits_coordinate_scaler.json")
for name in source_files:
    nb.writefile(name)
nb.cell("code", """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Aktifkan GPU di Settings Kaggle.")

    run_args = [
        "--percents", percents, "--seeds", seeds, "--min-confidence", str(MIN_CONFIDENCE),
        "--unlabeled-per-label", str(UNLABELED_PER_LABEL), "--max-unlabeled", str(MAX_UNLABELED),
    ]
    if DATA_DIR:
        run_args.extend(("--data", DATA_DIR))
    sources = ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_pendigits.py", "pendigits_coordinate_scaler.json")
    fingerprint = hashlib.sha256(repr(run_args).encode())
    for name in sources:
        fingerprint.update((WORK / name).read_bytes())
    tag = fingerprint.hexdigest()[:10]
    OUT = WORK / f"pendigits_trajectory_{MODE}_{tag}"
    if RESUME_ZIP and not OUT.exists():
        with ZipFile(RESUME_ZIP) as archive:
            previous = json.loads(archive.read("config.json"))
            expected = {
                "percents": list(map(int, percents.split(","))),
                "seeds": list(map(int, seeds.split(","))),
                "min_confidence": MIN_CONFIDENCE, "unlabeled_per_label": UNLABELED_PER_LABEL,
                "max_unlabeled": MAX_UNLABELED,
                "source_sha256": {name: hashlib.sha256((WORK / name).read_bytes()).hexdigest() for name in sources},
            }
            if any(previous.get(key) != value for key, value in expected.items()):
                raise ValueError("ZIP resume memakai konfigurasi atau versi notebook lain.")
            archive.extractall(OUT)

    subprocess.run([sys.executable, "-u", str(WORK / "tabpfn_pendigits.py"),
                    "--out", str(OUT), *run_args], check=True, cwd=WORK)
""")
nb.cell("code", """
    archive = make_archive(str(WORK / f"hasil_tabpfn_pendigits_{MODE}_{tag}"), "zip", OUT)
    print(archive)
""")
notebook = {
    "cells": nb.cells,
    "metadata": {"accelerator": "GPU",
                 "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "file_extension": ".py"}},
    "nbformat": 4, "nbformat_minor": 5,
}
path = nb.NOTEBOOKS / "kaggle_tabpfn_pendigits.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
