"""Bundle the complete Graph SSL experiment for Kaggle."""

import base64
import gzip
import json
from textwrap import wrap

import buat_notebook as nb

nb.cell("markdown", """
    # Graph SSL multi-view, clustering, dan afinitas TabPFN

    Lampirkan dataset Kaggle tahap 7 yang berisi `label_01`, aktifkan GPU dan Internet,
    lalu **Run All**. Mode default `full`.

    | Dataset | Dua representasi untuk graf | Metrik utama |
    |---|---|---|
    | NHANES | Fitur terstandar dan kuantil fitur train | QWK terkalibrasi ↑ |
    | Pen Digits | Fitur gerak pena dan raster lintasan 16 × 16 | Macro-F1 ↑ |
    | Superconductivity | Fitur terstandar dan kuantil fitur train | MSE ↓ |

    | Mode | Fraksi label | Subset per fraksi | Skor metode di tiga dataset |
    |---|---|---:|---:|
    | `smoke` | 1% | 1 | 42 |
    | `pilot` | 1% | 5 | 210 |
    | `full` | 1%, 10%, 30% | 5 | 630 |

    Semua metode dalam satu perbandingan memakai subset label yang sama. Graf dibangun
    dari fitur train. Validasi dan test menjadi kueri. Bobot campuran dan ambang QWK
    dipilih di separuh validasi. Separuh sisanya dan test mengukur hasil. Test proyek
    sudah dipakai pada eksperimen sebelumnya.

    Di keluaran, `graph_path` memakai fitur lintasan untuk Pen Digits atau fitur terstandar
    untuk dataset lain. `graph_raster` memakai raster untuk Pen Digits atau fitur kuantil
    untuk dataset lain. `graph_multiview` menggabungkan dua graf dengan bobot sama.
    Pembandingnya mencakup TabPFN langsung, Graph SSL v1, dan kontrol yang memakai label asli.

    Untuk memulihkan laporan dari folder keluaran lengkap, isi `REPORT_FROM`. Pemulihan
    tidak menjalankan model.
""")
nb.cell("markdown", """
    ## Eksperimen utama

    `graph_teacher_affinity` memodifikasi kekuatan sisi pada graf train. Dua baris
    dengan prediksi TabPFN mirip tetap terhubung kuat. Jika prediksinya berbeda,
    bobot sisi turun hingga seperempat bobot awal. Node train berlabel memakai label
    asli sebagai sinyal, sedangkan node train tanpa label memakai prediksi TabPFN.
    Hanya label asli yang menjadi sumber propagasi. Baris evaluasi tidak mengubah graf.

    Uji utama adalah selisih berpasangan `graph_teacher_affinity` terhadap
    `graph_multiview` di validation-audit dan test. Dua metode memakai representasi,
    lingkungan graf, dan cara membaca prediksi yang sama.

    Inspirasi penggabungan sinyal model dan graf dari
    [Correct and Smooth](https://arxiv.org/abs/2010.13993).
""")
nb.cell("markdown", """
    ## Clustering

    Spectral, K-Means, dan GMM diuji dengan K otomatis dan K=10 sebagai pembanding
    tetap. K=10 sama dengan jumlah kelas Pen Digits. Untuk dua dataset lain,
    K=10 hanya titik pembanding. K otomatis dipilih secara terpisah di setiap dataset
    dari kandidat 6, 8, 10, 12, 16, 20, 24, dan 32. Pilih eigengap terbesar untuk
    Spectral, silhouette tertinggi untuk K-Means, dan BIC terendah untuk GMM.
    Semua kriteria memakai fitur train.

    Per dataset, `cluster_selection.json` menyimpan K terpilih dan skor tiap kandidat.
    [Tutorial spectral clustering](https://arxiv.org/abs/0711.0189) ·
    [Pemilihan GMM dengan BIC](https://scikit-learn.org/stable/auto_examples/mixture/plot_gmm_selection.html)
""")
nb.cell("code", """
    import hashlib
    import os
    import subprocess
    import sys
    from pathlib import Path
    from shutil import make_archive

    MODE = "full"  # smoke, pilot, full
    DATASETS = ["nhanes", "pendigits", "superconductivity"]
    DATA_DIR = ""  # opsional: folder induk label_01
    WEIGHT_PATH = ""  # opsional: checkpoint asli TabPFN 3.5
    REPORT_FROM = ""  # opsional: folder hasil run lama
    CHUNK = 256
    presets = {
        "smoke": ([1], [42]),
        "pilot": ([1], [42, 101, 202, 303, 404]),
        "full": ([1, 10, 30], [42, 101, 202, 303, 404]),
    }
    MODE = MODE.strip().lower()
    if MODE not in presets:
        raise ValueError("Pilih MODE smoke, pilot, atau full.")
    percents, masks = presets[MODE]
    WORK = Path("/kaggle/working")
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1")
    if not REPORT_FROM:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Aktifkan GPU di Settings Kaggle.")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn==10.2.0"], check=True)
""")

sources = ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_pendigits.py", "pendigits_coordinate_scaler.json",
           "tabpfn_ssl_benchmark.py", "tabpfn_graph_multiview.py")
for name in sources:
    nb.writefile(name)
payload = (nb.HERE / "label_masks_ssl.json").read_bytes()
packed = base64.b64encode(gzip.compress(payload, mtime=0)).decode("ascii")
chunks = "\n".join("    " + repr(part) for part in wrap(packed, 100))
nb.cell("code", f"""import base64
import gzip

packed_masks = (
{chunks}
)
(WORK / "graph_multiview_masks.json").write_bytes(gzip.decompress(base64.b64decode(packed_masks)))
source_files = {(*sources, 'graph_multiview_masks.json')!r}
""")
nb.cell("code", """
    args = ["--datasets", *DATASETS, "--percents", *map(str, percents),
            "--masks", *map(str, masks), "--chunk", str(CHUNK)]
    if DATA_DIR:
        args.extend(("--data", DATA_DIR))
    if WEIGHT_PATH:
        args.extend(("--weights", WEIGHT_PATH))
    run_name = f"complete_{MODE}"
    if REPORT_FROM:
        args = ["--report-from", REPORT_FROM]
        run_name = "recovered"
    fingerprint = hashlib.sha256(repr(args).encode())
    for name in source_files:
        fingerprint.update((WORK / name).read_bytes())
    tag = fingerprint.hexdigest()[:10]
    OUT = WORK / f"graph_multiview_{run_name}_{tag}"
    subprocess.run([sys.executable, "-u", str(WORK / "tabpfn_graph_multiview.py"),
                    "--out", str(OUT), *args], cwd=WORK, check=True)
""")
nb.cell("code", """
    from IPython.display import Markdown, display

    print(make_archive(str(WORK / f"hasil_graph_multiview_{run_name}_{tag}"), "zip", OUT))
    display(Markdown((OUT / "ringkasan.md").read_text()))
""")
notebook = {"cells": nb.cells, "metadata": {"accelerator": "GPU", "kernelspec": {
    "display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
path = nb.NOTEBOOKS / "kaggle_tabpfn_graph_multiview.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
