"""Buat notebook Kaggle untuk pilot TabPFN CF-MIC."""

import json

import buat_notebook as nb

nb.cell("markdown", """
    # Tahap 8b · Pilot CF-MIC dengan TabPFN 3.5

    Tambahkan **dataset split tahap 7** (`label_01/`, `label_10/`, `label_30/`).
    Aktifkan **GPU** (T4 x2 jika tersedia) dan **Internet**, lalu klik **Run All**.

    - `MODE = "pilot"` (default): 3 dataset, 1% label, seed 42/123/456.
      TabPFN langsung, loop hard dan sample, serta CF-MIC (K=2, L=1, M=4).
    - `MODE = "smoke"`: cek ketiga dataset pada seed 42, satu loop dan satu imputasi.
    - `MODE = "full"`: tambah 10% dan 30% label. `USE_TABICL = True` mengaktifkan opsi pembanding kedua.

    Unduh ZIP di sel terakhir. Ringkasan utama memakai validasi dan melaporkan test dari varian yang sama.
    `copy_rate.csv` mencatat seberapa sering prediksi ulang mempertahankan pseudo-label.
""")
nb.cell("code", """
    import hashlib
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    from shutil import make_archive, unpack_archive

    MODE = "pilot"  # smoke, pilot, atau full
    USE_TABICL = False
    UNLABELED_RATIO = 5  # 5 baris unlabeled per satu baris berlabel; 0 memakai batas 5.000
    DATA_DIR = ""  # otomatis jika kosong; isi jika beberapa dataset Kaggle terpasang
    RESUME_ZIP = ""  # opsional: path ZIP dari mode dan konfigurasi yang sama

    WORK = Path("/kaggle/working")
    sys.path.insert(0, str(WORK))
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1")
    if DATA_DIR:
        os.environ["DATA_DIR"] = DATA_DIR
    settings = {
        "smoke": ("1", "42", 1, 1),
        "pilot": ("1", "42,123,456", 2, 4),
        "full": ("1,10,30", "42,123,456", 2, 4),
    }
    percents, seeds, loops, imputations = settings[MODE]
    packages = ["tabpfn==10.2.0"] + (["tabicl==2.2.0"] if USE_TABICL else [])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
""")
for name in ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_loop.py"):
    nb.writefile(name)
nb.cell("code", """
    import torch
    from tabpfn_konteks import digest, find_data, weights

    gpus = min(2, torch.cuda.device_count())
    if not gpus:
        raise RuntimeError("Aktifkan GPU di Settings Kaggle.")
    workers = 1 if MODE == "smoke" else gpus
    data = find_data(os.environ.get("DATA_DIR"))
    os.environ["TABPFN_WEIGHTS"] = str(weights(WORK, os.environ.get("TABPFN_WEIGHTS")))
    args = [
        "--percents", percents, "--seeds", seeds, "--loops", str(loops),
        "--imputations", str(imputations), "--folds", "2", "--refresh-rounds", "1",
        "--backbones", "tabpfn,tabicl" if USE_TABICL else "tabpfn",
        "--unlabeled-ratio", str(UNLABELED_RATIO), "--workers", str(workers),
    ]
    source_files = ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_loop.py")
    config = {
        "mode": MODE, "args": args, "packages": packages,
        "source_sha256": {name: hashlib.sha256((WORK / name).read_bytes()).hexdigest() for name in source_files},
        "weights_sha256": digest(Path(os.environ["TABPFN_WEIGHTS"])),
        "splits": {str(p.relative_to(data)): digest(p)
                   for p in sorted(data.glob("label_*/*/*")) if p.suffix in (".npz", ".json")},
    }
    tag = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    OUT = WORK / f"cfmic_{MODE}_{tag}"
    if RESUME_ZIP and not OUT.exists():
        from zipfile import ZipFile

        with ZipFile(RESUME_ZIP) as archive:
            if json.loads(archive.read("config.json")) != config:
                raise ValueError("ZIP resume berasal dari konfigurasi, data, kode, atau jumlah GPU yang berbeda.")
        unpack_archive(RESUME_ZIP, OUT, format="zip")
    OUT.mkdir(exist_ok=True)
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    runner = [sys.executable, "-u", str(WORK / "tabpfn_loop.py"), "--data", str(data), "--out", str(OUT), *args]

    procs = [
        subprocess.Popen([*runner, "--worker", str(i)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}, cwd=WORK)
        for i in range(workers)
    ]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f"Worker gagal (exit {codes}). Output parsial tersimpan di {OUT}.")

    report = subprocess.run([*runner, "--summary"], check=True, text=True, stdout=subprocess.PIPE, cwd=WORK)
    (OUT / "ringkasan.md").write_text(report.stdout)
    print(report.stdout)
""")
nb.cell("code", """
    archive = make_archive(str(WORK / f"hasil_tabpfn_loop_{MODE}_{tag}"), "zip", OUT)
    print(archive)
""")
notebook = {"cells": nb.cells, "metadata": {
    "accelerator": "GPU",
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "file_extension": ".py"},
}, "nbformat": 4, "nbformat_minor": 5}
path = nb.NOTEBOOKS / "kaggle_tabpfn_loop.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
