"""Build the unified TANDEM experiment notebook."""

import base64
import gzip
import json
from textwrap import wrap

import buat_notebook as nb

nb.cell("markdown", """
    # TANDEM · satu metode SSL untuk tiga dataset

    TANDEM memakai **encoder neural dan encoder soft decision tree** dengan decoder
    yang sama. Kedua encoder belajar merekonstruksi fitur train dan menyelaraskan
    representasinya. Dua embedding digabungkan dan dibekukan. Prediktor akhir dilatih
    memakai label asli. Pretraining memakai loss dan konfigurasi demo penulis, dengan
    model dan loop training dari repo resmi pada commit `0ec87ae2`.

    | Dataset | Keluaran prediktor | Metrik utama |
    |---|---|---|
    | NHANES | Skor ordinal kontinu, dipetakan ke lima level dengan ambang dari validation-selection | QWK terkalibrasi ↑ |
    | Pen Digits | Probabilitas sepuluh kelas dari logistic regression | Macro-F1 ↑ |
    | Superconductivity | Target kontinu dari MLP regressor | MSE ↓ |

    NHANES memakai regressor TANDEM dan aturan evaluasi ordinal proyek. Paper TANDEM
    menguji klasifikasi dan regresi. Notebook ini menguji penerapannya pada split proyek
    dengan readout beku dan kalibrasi ordinal. Tidak ada pemilihan model melalui test.
    [Paper NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8895d183c0b50b72ae669d3c990f037b-Abstract-Conference.html) ·
    [Kode penulis](https://github.com/erelnaor3/tandem/tree/0ec87ae20c3603820239a175fc58b95765a0fb0b)

    | Metode | Data yang dipakai |
    |---|---|
    | `tandem_ssl` | Seluruh fitur train untuk rekonstruksi, label subset untuk readout |
    | `tandem_labeled` | Rekonstruksi hanya dari baris subset berlabel dan readout dari label yang sama |
    | `tabpfn` | TabPFN 3.5 langsung pada subset yang sama |

    Kedua kontrol membantu mengukur selisih terhadap TabPFN dan tambahan dari data
    tanpa label. Jumlah epoch rekonstruksi sama, sedangkan jumlah update batch
    mengikuti jumlah baris tiap kondisi. Fitur validasi dan test hanya ditransformasi
    oleh encoder yang sudah dilatih. Test proyek sudah pernah dipakai pada eksperimen lain.

    Lampirkan dataset tahap 7 yang memuat `label_01`, aktifkan GPU dan Internet, lalu **Run All**.
    Default **full** memakai tiga dataset × tiga fraksi label (1%, 10%, 30%) × lima subset
    × tiga metode = **135 hasil**. `pilot` memakai 1% dengan lima subset. `smoke` memakai 1%
    dengan subset 42 pada ketiga dataset. ZIP berisi prediksi, skor, dan selisih berpasangan.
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
    MODES = {
        "smoke": ([1], [42]),
        "pilot": ([1], [42, 101, 202, 303, 404]),
        "full": ([1, 10, 30], [42, 101, 202, 303, 404]),
    }
    MODE = MODE.strip().lower()
    percents, masks = MODES[MODE]
    WORK = Path("/kaggle/working")
    WORK.mkdir(parents=True, exist_ok=True)
    COMMIT = "0ec87ae20c3603820239a175fc58b95765a0fb0b"
    REPO_URL = "https://github.com/erelnaor3/tandem.git"
    REPO = Path("/tmp/tandem_ssl_upstream") / COMMIT
    REPO.parent.mkdir(exist_ok=True)
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1",
                      OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Aktifkan GPU di Settings Kaggle.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn==10.2.0"], check=True)
    if not (REPO / ".git").is_dir():
        subprocess.run(["git", "init", "-q", str(REPO)], check=True)
    current = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--verify", "HEAD"],
                             text=True, capture_output=True).stdout.strip()
    if current != COMMIT:
        subprocess.run(["git", "-C", str(REPO), "fetch", "-q", "--depth", "1", REPO_URL, COMMIT], check=True)
        subprocess.run(["git", "-C", str(REPO), "checkout", "-q", "--detach", COMMIT], check=True)
""")
sources = ("stage8_common.py", "tabpfn_konteks.py", "tabular_ssl_tandem.py")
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
    args = ["--repo", str(REPO), "--data", str(data), "--datasets", *DATASETS,
            "--percents", *map(str, percents), "--masks", *map(str, masks)]
    if WEIGHT_PATH:
        args.extend(("--weights", WEIGHT_PATH))
    packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    fingerprint = hashlib.sha256(json.dumps(args).encode())
    fingerprint.update(packages.encode())
    for name in source_files:
        fingerprint.update((WORK / name).read_bytes())
    OUT = WORK / f"hasil_ssl_tandem_{MODE}_{fingerprint.hexdigest()[:10]}"
    OUT.mkdir(exist_ok=True)
    (OUT / "packages.txt").write_text(packages)
    (OUT / "tandem_source.json").write_text(json.dumps({"url": REPO_URL, "commit": COMMIT}, indent=2))
    try:
        subprocess.run([sys.executable, "-u", str(WORK / "tabular_ssl_tandem.py"),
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
path = nb.NOTEBOOKS / "kaggle_ssl_tandem_3_dataset.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
