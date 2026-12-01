"""Build the standalone Kaggle notebook for the paired SSL benchmark."""

import base64
import gzip
import json
from textwrap import wrap

import buat_notebook as nb

nb.cell("markdown", """
    # TabPFN 3.5 · koreksi graf dan pseudo-label SSL

    Lampirkan split dari `7-tabpfn-latent/kaggle_data.zip` sebagai dataset Kaggle, aktifkan GPU
    dan Internet, lalu jalankan semua sel. Notebook sudah membawa subset label alternatif.
    `DATA_DIR` opsional dan menunjuk ke folder yang berisi `label_01`.

    | Mode | Fraksi label | Subset label per fraksi | Hasil metode di tiga dataset |
    |---|---|---:|---:|
    | `smoke` | 1% | 1 | 24 |
    | `pilot` | 1% | 3 | 72 |
    | `full` | 1%, 10%, 30% | 5 | 360 |

    | Metode | Prediksi |
    |---|---|
    | `tabpfn` | TabPFN 3.5 langsung dengan label asli |
    | `supervised_ensemble` | Campuran TabPFN langsung dengan koreksi tetangga berlabel, ExtraTrees, atau TabPFN fitur lintasan pada Pen Digits |
    | `residual_labeled` | Koreksi kesalahan TabPFN memakai tetangga berlabel |
    | `residual_ssl` | Koreksi kesalahan TabPFN yang disebarkan lewat graf seluruh train |
    | `graph_ssl` | Campuran TabPFN dan prediksi dari propagasi label pada graf train |
    | `selftrain_teacher` | Konteks TabPFN ditambah pseudo-label dari TabPFN |
    | `selftrain_graph` | Baris pseudo-label yang sama, dengan target dikoreksi graf |
    | `ssl_ensemble` | Ensemble supervised ditambah salah satu prediksi SSL sesuai validasi |

    Kesalahan pada train berlabel dihitung dari prediksi out-of-fold. Graf hanya berisi train.
    Validasi dan test mengambil sinyal dari graf sebagai query terpisah. Semua metode mewarisi
    preprocessing split tahap 7. Baseline memakai subset label yang sama pada tiap perbandingan.
    Bobot campuran dan ambang QWK dipilih pada separuh validasi, lalu diterapkan pada separuh
    validasi sisanya dan test. Test menggunakan split proyek yang sudah dipakai sebelumnya.

    Lihat `ringkasan.md` untuk perbaikan dan jumlah kemenangan per subset label. Bandingkan
    `ssl_ensemble` dengan `tabpfn` untuk melihat gain total dan dengan
    `supervised_ensemble` untuk melihat tambahan dari data tanpa label.
    [Correct and Smooth](https://arxiv.org/abs/2010.13993) menginspirasi koreksi berbasis graf.
""")
nb.cell("code", """
    import hashlib
    import os
    import subprocess
    import sys
    from pathlib import Path
    from shutil import make_archive

    MODE = "pilot"  # smoke, pilot, full
    DATASETS = ["nhanes", "pendigits", "superconductivity"]
    DATA_DIR = ""
    WEIGHT_PATH = ""  # opsional untuk checkpoint asli TabPFN 3.5 yang telah diunduh
    CHUNK = 256
    POOL_ROWS = 4000
    PSEUDO_CAP = 768

    presets = {
        "smoke": ([1], [42]),
        "pilot": ([1], [42, 101, 202]),
        "full": ([1, 10, 30], [42, 101, 202, 303, 404]),
    }
    MODE = MODE.strip().lower()
    if MODE not in presets:
        raise ValueError("Pilih MODE dari smoke, pilot, atau full.")
    percents, masks = presets[MODE]
    WORK = Path("/kaggle/working")
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Aktifkan GPU di Settings Kaggle.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn==10.2.0"], check=True)
""")

sources = ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_pendigits.py",
           "pendigits_coordinate_scaler.json", "tabpfn_ssl_benchmark.py")
for source in sources:
    nb.writefile(source)

packed = base64.b64encode(gzip.compress((nb.HERE / "label_masks_ssl.json").read_bytes(), mtime=0)).decode("ascii")
parts = "\n".join("    " + repr(part) for part in wrap(packed, 100))
nb.cell("code", f"""import base64
import gzip

# Subset label dan checksum split tahap 7.
packed_masks = (
{parts}
)
(WORK / "label_masks_ssl.json").write_bytes(gzip.decompress(base64.b64decode(packed_masks)))
""")
nb.cell("code", f"source_files = {(*sources, 'label_masks_ssl.json')!r}")
nb.cell("code", """
    args = [
        "--datasets", *DATASETS, "--percents", *map(str, percents), "--masks", *map(str, masks),
        "--chunk", str(CHUNK), "--pool-rows", str(POOL_ROWS), "--pseudo-cap", str(PSEUDO_CAP),
    ]
    if DATA_DIR:
        args.extend(("--data", DATA_DIR))
    if WEIGHT_PATH:
        args.extend(("--weights", WEIGHT_PATH))
    fingerprint = hashlib.sha256(repr(args).encode())
    for source in source_files:
        fingerprint.update((WORK / source).read_bytes())
    tag = fingerprint.hexdigest()[:10]
    OUT = WORK / f"ssl_benchmark_{MODE}_{tag}"
    subprocess.run([sys.executable, "-u", str(WORK / "tabpfn_ssl_benchmark.py"),
                    "--out", str(OUT), *args], cwd=WORK, check=True)
""")
nb.cell("code", """
    from IPython.display import Markdown, display

    archive = make_archive(str(WORK / f"hasil_ssl_benchmark_{MODE}_{tag}"), "zip", OUT)
    print(archive)
    display(Markdown((OUT / "ringkasan.md").read_text()))
""")
notebook = {"cells": nb.cells,
            "metadata": {"accelerator": "GPU", "kernelspec": {
                "display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "file_extension": ".py"}},
            "nbformat": 4, "nbformat_minor": 5}
path = nb.NOTEBOOKS / "kaggle_tabpfn_ssl_benchmark.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
