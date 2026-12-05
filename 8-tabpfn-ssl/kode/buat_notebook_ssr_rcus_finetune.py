"""Build the Kaggle notebook for SSR-RCUS fine-tuning on TabPFN."""

import base64
import gzip
import json
from textwrap import wrap

import buat_notebook as nb

nb.cell("markdown", """
    # Fine-tuning TabPFN 3.5 dengan SSR-RCUS

    Loss prediksi dan ranking melewati head MLP dan bisa mengubah bobot TabPFN.
    Semua varian MLP berangkat dari checkpoint yang sama. Baseline langsung
    memakai decoder native. Varian MLP memakai embedding kueri dan decoder eksternal.

    | Metode | Bobot yang dilatih | Loss |
    |---|---|---|
    | TabPFN 3.5 langsung | Tidak ada | Inferensi native |
    | `frozen_supervised`, `frozen_rcus` | Head MLP | Supervised atau RCUS |
    | `last2_supervised`, `last2_rcus` | Head MLP, dua blok ICL terakhir, normalisasi keluaran | Supervised atau RCUS |
    | `full_supervised`, `full_rcus` | Head MLP dan seluruh jalur embedding tugas aktif | Supervised atau RCUS |
    | `full_rcus_labeled` | Sama dengan `full_rcus` | RCUS MixUp pada kueri berlabel |
    | `full_rcus_angular` | Sama dengan `full_rcus` | RCUS dengan rotasi cosine 0.3–0.5 pada kueri tanpa label |

    Bandingkan `full_rcus` atau `last2_rcus` dengan `frozen_rcus` untuk
    mengukur efek membuka bobot. Bandingkan `full_rcus` dengan
    `full_rcus_labeled` untuk mengukur kontribusi data tanpa label. Decoder
    native TabPFN tetap beku pada varian MLP. Metadata mencatat jumlah parameter
    trainable dan perubahan aktual salah satu bobot pada langkah pertama.

    Satu episode membagi train berlabel menjadi konteks dan kueri yang tidak
    beririsan. Hanya label konteks yang masuk ke TabPFN. Kueri tanpa label diambil
    dari train. Varian dasar membuat pseudo-target tanpa gradien dan melakukan
    MixUp pada representasi bersih. Superconductivity dan NHANES memakai L1
    pada target berskala konteks dan ranking MixUp. Pen Digits memakai CE
    dan soft-label MixUp dari adaptasi tahap 6. [SSR-RCUS](https://ojs.aaai.org/index.php/AAAI/article/download/39487/43448) ·
    [Arsitektur TabPFN v10.2.0](https://github.com/PriorLabs/TabPFN/blob/v10.2.0/src/tabpfn/architectures/tabpfn_v3_5.py)

    Untuk VRAM, varian MLP memakai paling banyak 64 baris konteks saat training
    dan 128 saat evaluasi. Konteks evaluasi dipilih dari train dengan seed yang
    sama untuk semua varian MLP. Baseline langsung memakai seluruh subset berlabel
    serta preprocessing dan ensemble native. Checkpoint dan ambang NHANES dipilih
    di validation-selection. Validation-audit dan test dipakai untuk pelaporan.

    ## Jalankan di Kaggle

    Lampirkan dataset tahap 7 yang berisi folder `label_01`, aktifkan GPU dan
    Internet, lalu **Run All**. Isi `WEIGHT_PATH` bila checkpoint memakai Kaggle
    Input. Default `full` memakai tiga dataset, 1%/10%/30% label, lima subset,
    dan sembilan metode. Batasnya 100 langkah per varian. `pilot` memakai 1%
    dengan lima subset dan batas langkah yang sama. `smoke` memakai 1%, subset 42,
    dan dua langkah untuk memeriksa gradien di ketiga dataset. Fine-tuning penuh
    memakai activation checkpointing.

    ZIP di `/kaggle/working` berisi skor, prediksi, selisih berpasangan, dan riwayat
    training. Varian yang selesai disimpan satu per satu. Jalankan ulang sel
    eksperimen di workspace yang sama untuk melanjutkan varian yang tertunda.
""")
nb.cell("code", """
    import hashlib
    import json
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    MODE = "full"  # smoke, pilot, full
    DATASETS = ["nhanes", "pendigits", "superconductivity"]
    DATA_DIR = ""  # opsional: folder induk label_01
    WEIGHT_PATH = ""  # opsional: checkpoint asli TabPFN 3.5
    CONTEXT_ROWS = 64
    EVAL_CONTEXT_ROWS = 128
    QUERY_CHUNK = 96
    MODES = {
        "smoke": ([1], [42], 2),
        "pilot": ([1], [42, 101, 202, 303, 404], 100),
        "full": ([1, 10, 30], [42, 101, 202, 303, 404], 100),
    }
    MODE = MODE.strip().lower()
    percents, masks, steps = MODES[MODE]
    WORK = Path("/kaggle/working")
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1",
                      OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      TABPFN_MODEL_CACHE_SIZE="0")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Aktifkan GPU di Settings Kaggle.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "tabpfn==10.2.0"], check=True)
""")
sources = ("stage8_common.py", "tabpfn_konteks.py", "tabular_ssl_tandem.py",
           "tabpfn_ssr_rcus_heads.py", "tabpfn_ssr_rcus_finetune.py")
for name in sources:
    nb.writefile(name)

packed = base64.b64encode(gzip.compress((nb.HERE / "label_masks_ssl.json").read_bytes(), mtime=0)).decode()
chunks = "\n".join("    " + repr(part) for part in wrap(packed, 100))
nb.cell("code", f"""import base64
import gzip

encoded_masks = (
{chunks}
)
(WORK / "label_masks_ssl.json").write_bytes(gzip.decompress(base64.b64decode(encoded_masks)))
source_files = {(*sources, 'label_masks_ssl.json')!r}
""")
nb.cell("code", """
    roots = [Path(DATA_DIR) / "label_01"] if DATA_DIR else sorted(Path("/kaggle/input").rglob("label_01"))
    split_masks = json.loads((WORK / "label_masks_ssl.json").read_text())
    data = next((root.parent for root in roots if all(
        (root / ds / "manifest.json").is_file() and
        all((root / ds / name).is_file() and
            hashlib.sha256((root / ds / name).read_bytes()).hexdigest() == check
            for name, check in split_masks[ds]["split_sha256"].items())
        for ds in DATASETS)), None)
    if data is None:
        raise FileNotFoundError("Lampirkan split tahap 7 yang berisi label_01.")
    args = ["--data", str(data), "--percents", *map(str, percents),
            "--masks", *map(str, masks), "--steps", str(steps), "--context", str(CONTEXT_ROWS),
            "--eval-context", str(EVAL_CONTEXT_ROWS), "--chunk", str(QUERY_CHUNK)]
    if WEIGHT_PATH:
        args.extend(("--weights", WEIGHT_PATH))
    packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    fingerprint = hashlib.sha256(json.dumps(args).encode())
    fingerprint.update(packages.encode())
    for name in source_files:
        fingerprint.update((WORK / name).read_bytes())
    OUT = WORK / f"hasil_tabpfn_ssr_rcus_finetune_{MODE}_{fingerprint.hexdigest()[:10]}"
    OUT.mkdir(exist_ok=True)
    (OUT / "packages.txt").write_text(packages)
    try:
        subprocess.run([sys.executable, "-u", str(WORK / "tabpfn_ssr_rcus_finetune.py"),
                        "--out", str(OUT), *args], cwd=WORK, check=True)
    finally:
        if (OUT / "scores.csv").is_file():
            print(shutil.make_archive(str(OUT), "zip", OUT))
""")
nb.cell("code", """
    from IPython.display import Markdown, display

    display(Markdown((OUT / "ringkasan.md").read_text()))
""")
notebook = {"cells": nb.cells, "metadata": {"accelerator": "GPU", "kernelspec": {
    "display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
path = nb.NOTEBOOKS / "kaggle_tabpfn_ssr_rcus_finetune.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
