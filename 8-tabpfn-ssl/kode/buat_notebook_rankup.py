"""Buat notebook Kaggle untuk RankUp dan distilasi TabPFN beku."""

import json

import buat_notebook as nb

nb.cell("markdown", """
    # TabPFN 3.5 · RankUp dan ablasi distilasi

    Tambahkan dataset split tahap 7 yang berisi `label_01/`, `label_10/`, dan `label_30/`.
    Aktifkan GPU (T4 x2 jika tersedia) dan Internet, lalu jalankan semua sel.

    **Default:** `PACK = "core"`, `MODE = "pilot"`. Ini menghasilkan 90 hasil
    (10 varian × 3 dataset × 3 seed, 1% label), termasuk 9 prediksi TabPFN langsung.
    Pilih `smoke` untuk 1 seed dan 200 langkah, atau `full` untuk 1%, 10%, dan 30%.

    | Paket | Isi |
    |---|---|
    | core | TabPFN langsung, kontrol MLP, empat kombinasi RankUp, dan rotasi di embedding vs hidden MLP |
    | student | MLP, linear head, dan TabM sebagai murid |
    | imbalance | Weighted vs unweighted cross-entropy pada Pen Digits |
    | all | Gabungan semua varian |

    Bobot TabPFN beku. Saat training, hanya parameter murid yang diperbarui.
    Unduh ZIP di sel terakhir untuk melihat ringkasan dan selisih berpasangan per seed.
""")
nb.cell("code", """
    import hashlib
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    from zipfile import ZipFile, ZIP_DEFLATED

    MODE = "pilot"  # smoke, pilot, full
    PACK = "core"  # core, student, imbalance, all
    DATASETS = "nhanes,pendigits,superconductivity"
    DATA_DIR = ""  # kosong = cari dataset di /kaggle/input
    RESUME_ZIP = ""  # opsional, ZIP hasil notebook ini dengan konfigurasi yang sama

    WORK = Path("/kaggle/working")
    sys.path.insert(0, str(WORK))
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1")
    packages = ["tabpfn==10.2.0"] + (["tabm==0.0.3"] if PACK in ("student", "all") else [])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)

    settings = {
        "smoke": ("1", "42", 200, 512),
        "pilot": ("1", "42,123,456", 3000, 5000),
        "full": ("1,10,30", "42,123,456", 3000, 5000),
    }
    percents, seeds, steps, limit = settings[MODE]
""")
for name in ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_rankup.py"):
    nb.writefile(name)
nb.cell("code", """
    import torch

    from tabpfn_konteks import digest, find_data, split_files, weights

    gpus = min(2, torch.cuda.device_count())
    if not gpus:
        raise RuntimeError("Aktifkan GPU di Settings Kaggle.")
    workers = 1 if MODE == "smoke" else gpus
    data = find_data(DATA_DIR)
    checkpoint = weights(WORK, os.environ.get("TABPFN_WEIGHTS"))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu_ids = visible.split(",") if visible else [str(i) for i in range(gpus)]

    run_args = [
        "--pack", PACK, "--datasets", DATASETS, "--percents", percents, "--seeds", seeds,
        "--steps", str(steps), "--max-unlabeled", str(limit), "--workers", str(workers),
    ]
    config = {
        "mode": MODE, "args": run_args, "packages": packages,
        "weights_sha256": digest(checkpoint),
        "data_sha256": hashlib.sha256("".join(digest(p) for p in split_files(data)).encode()).hexdigest(),
        "source_sha256": {name: digest(WORK / name)
                          for name in ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_rankup.py")},
    }
    tag = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    OUT = WORK / f"tabpfn_rankup_{PACK}_{MODE}_{tag}"
    if RESUME_ZIP and not OUT.exists():
        with ZipFile(RESUME_ZIP) as archive:
            if json.loads(archive.read("config.json")) != config:
                raise ValueError("ZIP resume berasal dari konfigurasi, data, atau kode yang berbeda.")
            archive.extractall(OUT)
    OUT.mkdir(exist_ok=True)
    (OUT / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    runner = [sys.executable, "-u", str(WORK / "tabpfn_rankup.py"), "--data", str(data),
              "--weights", str(checkpoint), "--out", str(OUT), *run_args]
    procs = []
    try:
        for i in range(workers):
            procs.append(subprocess.Popen([*runner, "--worker", str(i)],
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu_ids[i]}, cwd=WORK))
        exits = [proc.wait() for proc in procs]
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    if any(exits):
        raise RuntimeError(f"Worker gagal (exit {exits}). Output parsial tersimpan di {OUT}.")
    subprocess.run([*runner, "--summary"], check=True, cwd=WORK)
    print((OUT / "ringkasan.md").read_text())
""")
nb.cell("code", """
    archive = WORK / f"hasil_tabpfn_rankup_{PACK}_{MODE}_{tag}.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(OUT.rglob("*")):
            relative = path.relative_to(OUT)
            if path.is_file() and relative.parts[0] != "cache" and path.suffix != ".tmp":
                bundle.write(path, relative)
    print(archive)
""")

notebook = {
    "cells": nb.cells,
    "metadata": {"accelerator": "GPU",
                 "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "file_extension": ".py"}},
    "nbformat": 4, "nbformat_minor": 5,
}
path = nb.NOTEBOOKS / "kaggle_tabpfn_rankup.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
