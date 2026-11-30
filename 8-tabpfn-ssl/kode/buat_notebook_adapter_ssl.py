"""Build the self-contained Kaggle notebook for the TabPFN SSL adapter."""

import json

import buat_notebook as nb

nb.cell("markdown", """
    # TabPFN 3.5 · Adapter tetangga SSL

    Tambahkan dataset split tahap 7 (folder `label_01/`, `label_10/`, `label_30/`).
    Aktifkan **GPU** dan **Internet**, lalu klik **Run All**. Notebook mengunduh bobot TabPFN
    dan menyisipkan adapter tepat sebelum decoder asli. Hanya bobot adapter yang dilatih.

    | Varian | Referensi untuk adapter | Loss |
    |---|---|---|
    | `tabpfn` | TabPFN langsung | — |
    | `adapter_local` | Representasi query sendiri | Supervised |
    | `adapter_random` | Referensi acak dari train tanpa label | Supervised |
    | `adapter_neighbors` | Tetangga cosine dari train tanpa label | Supervised |
    | `adapter_ssl` | Tetangga cosine dari train tanpa label | Supervised + konsistensi |

    Kontrol yang dilatih memakai regularisasi ringan terhadap prediksi decoder beku.
    Loss supervised memakai cross-entropy di Pen Digits dan NLL distribusi TabPFN di NHANES
    dan Superconductivity. Varian SSL mencocokkan distribusi prediksi setelah dropout tetangga.

    **Pilot** memakai tiga dataset, 1% label, seed 42, 123, 456 (45 hasil).
    **Smoke** memakai satu seed dan langkah training pendek (15 hasil).
    **Full** mencakup 1%, 10%, 30% label dan tiga seed (135 hasil).
    Metrik utama validasi adalah QWK terkalibrasi, Macro-F1, dan MSE berturut-turut.
""")
nb.cell("code", """
    import hashlib
    import os
    import subprocess
    import sys
    from pathlib import Path
    from shutil import make_archive
    from zipfile import ZipFile

    MODE = "pilot"  # smoke, pilot, full
    DATASETS = "nhanes,pendigits,superconductivity"
    DATA_DIR = ""  # kosong = cari split di /kaggle/input
    WEIGHT_PATH = ""  # opsional: checkpoint TabPFN 3.5 yang sudah dilampirkan
    RESUME_ZIP = ""  # opsional: ZIP hasil dari notebook dan konfigurasi yang sama
    BANK_ROWS = 256
    NEIGHBORS = 8
    QUERY_CHUNK = 768

    presets = {
        "smoke": ("1", "42", 10),
        "pilot": ("1", "42,123,456", 120),
        "full": ("1,10,30", "42,123,456", 120),
    }
    MODE = MODE.strip().lower()
    if MODE not in presets:
        raise ValueError(f"MODE {MODE!r} tidak dikenal. Pilih smoke, pilot, atau full.")
    percents, seeds, steps = presets[MODE]
    WORK = Path("/kaggle/working")
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn==10.2.0"], check=True)
""")
sources = ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_adapter_ssl.py")
for name in sources:
    nb.writefile(name)
nb.cell("code", """
    import torch

    gpu_count = min(2, torch.cuda.device_count())
    if gpu_count == 0:
        raise RuntimeError("Aktifkan GPU di Settings Kaggle.")

    run_args = [
        "--datasets", DATASETS, "--percents", percents, "--seeds", seeds, "--steps", str(steps),
        "--bank", str(BANK_ROWS), "--neighbors", str(NEIGHBORS), "--chunk", str(QUERY_CHUNK),
    ]
    if DATA_DIR:
        run_args.extend(("--data", DATA_DIR))
    if WEIGHT_PATH:
        run_args.extend(("--weights", WEIGHT_PATH))
    fingerprint = hashlib.sha256(repr(run_args).encode())
    for name in ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_adapter_ssl.py"):
        fingerprint.update((WORK / name).read_bytes())
    tag = fingerprint.hexdigest()[:10]
    OUT = WORK / f"tabpfn_adapter_ssl_{MODE}_{tag}"
    cmd = [sys.executable, "-u", str(WORK / "tabpfn_adapter_ssl.py"), "--out", str(OUT), *run_args]

    if RESUME_ZIP and not OUT.exists():
        with ZipFile(RESUME_ZIP) as archive:
            archive.extractall(OUT)
    workers = []
    try:
        for gpu in range(gpu_count):
            env = os.environ.copy()
            visible = env.get("CUDA_VISIBLE_DEVICES", "").split(",")
            env["CUDA_VISIBLE_DEVICES"] = visible[gpu] if visible[gpu:gpu + 1] and visible[gpu] else str(gpu)
            workers.append(subprocess.Popen([*cmd, "--worker", str(gpu), "--workers", str(gpu_count)],
                                            cwd=WORK, env=env))
        exit_codes = [worker.wait() for worker in workers]
        if any(exit_codes):
            raise RuntimeError(f"Worker Kaggle berhenti dengan kode {exit_codes}. Cek log tiap grup.")
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()
    if gpu_count > 1:
        subprocess.run([*cmd, "--summary"], check=True, cwd=WORK)
""")
nb.cell("code", """
    archive = make_archive(str(WORK / f"hasil_tabpfn_adapter_ssl_{MODE}_{tag}"), "zip", OUT)
    print(archive)
    summary = OUT / "ringkasan.md"
    if summary.exists():
        from IPython.display import Markdown, display
        display(Markdown(summary.read_text()))
""")
notebook = {
    "cells": nb.cells,
    "metadata": {"accelerator": "GPU",
                 "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "file_extension": ".py"}},
    "nbformat": 4, "nbformat_minor": 5,
}
path = nb.NOTEBOOKS / "kaggle_tabpfn_adapter_ssl.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
