"""Build a single Kaggle notebook for three task-specific paper methods."""

import base64
import gzip
import json
from textwrap import wrap

import buat_notebook as nb

nb.cell("markdown", """
    # Pembanding SSL dari paper · tiga dataset

    Lampirkan dataset tahap 7 yang berisi `label_01`, aktifkan **GPU** dan **Internet**,
    lalu **Run All**. Default `full` memakai 1%, 10%, dan 30% label, masing-masing dengan lima
    subset proyek. Mode `smoke` tetap memakai algoritme lengkap, dengan satu subset 1%
    per dataset. Satu run full menghasilkan **135 skor metode**.

    | Dataset | Metode SSL | Kontrol berlabel | Metrik proyek |
    |---|---|---|---|
    | NHANES | SEMI2 dengan all-threshold logistic loss | Model ordinal sama dengan loss supervised | QWK terkalibrasi ↑ |
    | Pen Digits | CC-SSL dengan dua populasi evolusioner | Dua view yang sama, label asli saja | Macro-F1 ↑ |
    | Superconductivity | CoGameReg dengan bobot Shapley tetap | Model dan bobot awal sama, tanpa pseudo-label | MSE ↓ |

    TabPFN 3.5 langsung ikut di setiap subset. Validation-selection, validation-audit,
    dan test mengikuti split benchmark Graph SSL sebelumnya. Test sudah digunakan
    dalam eksperimen proyek.

    - **NHANES.** Reimplementasi persamaan 10, 16–17, 31–32, dan 35 dari paper SEMI.
      Model satu hidden layer 256 ReLU, Adam 1.000 epoch, learning rate 0,005,
      weight decay 0,0001, dan gamma 0,5 mengikuti §6.2. Ambang dibuat berurutan lewat
      softplus dan penalti paper tetap dipakai. Prior kelas diestimasi dari label subset.
      Lima level asli dipertahankan. QWK utama dikalibrasi di validation-selection
      seperti TabPFN. QWK dan MAE dengan ambang native juga disimpan.
      [Paper SEMI](https://arxiv.org/html/1901.11351v3#S6.SS2)
    - **Pen Digits.** Memanggil fungsi penulis untuk coevolution dan co-training, dengan
      populasi 6 + 6, 50 generasi, dan bobot fitness terpilih di paper. Probe 120
      label diambil dari validation-selection. Sisa validation-selection dipakai untuk
      fitness. Audit dan test tetap terpisah. Kontrol dua view memakai konfigurasi view
      terpilih yang sama, dengan penambahan pseudo-label dimatikan.
      [Paper CC-SSL](https://arxiv.org/html/2604.16412v1#S4.SS2) ·
      [Kode](https://github.com/jamaltoutouh/cc-ssl-gecco2026)
    - **Superconductivity.** Memanggil kode penulis dengan enam regressor, parameter
      benchmark upstream, dan standardisasi berdasarkan baris berlabel saja.
      Data memakai grouped split proyek. Kontrol menghentikan proses setelah model
      dan bobot Shapley awal diperoleh dari label asli.
      [Paper CoGameReg](https://arxiv.org/html/2610.12884v1#S4.SS1) ·
      [Kode](https://github.com/ACE020215/CoGameReg)

    Ini evaluasi metode paper pada dataset proyek. SEMI2 merupakan pembanding ordinal
    dari 2021. Ketiganya perlu dievaluasi terhadap baseline lokal sebelum menyimpulkan keunggulan.
    Hasil per subset, tabel Markdown, dan riwayat sumber disimpan dalam ZIP.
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
    WEIGHT_PATH = ""  # opsional: checkpoint TabPFN 3.5
    MODES = {
        "smoke": ([1], [42]),
        "pilot": ([1], [42, 101, 202, 303, 404]),
        "full": ([1, 10, 30], [42, 101, 202, 303, 404]),
    }
    percents, masks = MODES[MODE.strip().lower()]
    WORK = Path("/kaggle/working")
    WORK.mkdir(parents=True, exist_ok=True)
    REPOS = {
        "cc": ("https://github.com/jamaltoutouh/cc-ssl-gecco2026.git", "9b2c1653fbe0a0b95accfa6ef3088dce7fd6d490"),
        "cogame": ("https://github.com/ACE020215/CoGameReg.git", "592082f044d89c082958e385b51c624b0390b9ea"),
    }
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1",
                      OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "tabpfn==10.2.0", "openml", "xgboost==3.2.0"], check=True)

    def checkout(name):
        url, commit = REPOS[name]
        target = Path("/tmp/ssl_paper_repos") / name
        target.parent.mkdir(exist_ok=True)
        if not (target / ".git").is_dir():
            subprocess.run(["git", "init", "-q", str(target)], check=True)
        current = subprocess.run(["git", "-C", str(target), "rev-parse", "--verify", "HEAD"],
                                 text=True, capture_output=True).stdout.strip()
        if current != commit:
            subprocess.run(["git", "-C", str(target), "fetch", "-q", "--depth", "1", url, commit], check=True)
            subprocess.run(["git", "-C", str(target), "checkout", "-q", "--detach", commit], check=True)
        return target
""")
sources = ("stage8_common.py", "tabpfn_konteks.py", "tabular_ssl_metode_paper.py")
for name in sources:
    nb.writefile(name)

compressed = base64.b64encode(gzip.compress((nb.HERE / "label_masks_ssl.json").read_bytes(), mtime=0)).decode()
chunks = "\n".join("    " + repr(part) for part in wrap(compressed, 100))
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
        (root / name / "manifest.json").is_file() and
        all((root / name / file).is_file() and
            hashlib.sha256((root / name / file).read_bytes()).hexdigest() == checksum
            for file, checksum in split_masks[name]["split_sha256"].items())
        for name in DATASETS)), None)
    if data is None:
        raise FileNotFoundError("Split tahap 7 tidak ditemukan atau checksum berbeda.")
    cc = checkout("cc") if "pendigits" in DATASETS else Path("/tmp/ssl_paper_repos/cc")
    cogame = checkout("cogame") if "superconductivity" in DATASETS else Path("/tmp/ssl_paper_repos/cogame")
    args = ["--data", str(data), "--cc-repo", str(cc), "--cogame-repo", str(cogame),
            "--datasets", *DATASETS, "--percents", *map(str, percents), "--masks", *map(str, masks)]
    if WEIGHT_PATH:
        args.extend(("--weights", WEIGHT_PATH))
    fingerprint = hashlib.sha256(json.dumps([args, REPOS], sort_keys=True).encode())
    packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    fingerprint.update(packages.encode())
    for filename in source_files:
        fingerprint.update((WORK / filename).read_bytes())
    OUT = WORK / f"hasil_ssl_metode_paper_{MODE}_{fingerprint.hexdigest()[:10]}"
    OUT.mkdir(exist_ok=True)
    (OUT / "packages.txt").write_text(packages)
    (OUT / "sources.json").write_text(json.dumps(REPOS, indent=2))
    try:
        subprocess.run([sys.executable, "-u", str(WORK / "tabular_ssl_metode_paper.py"),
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
path = nb.NOTEBOOKS / "kaggle_ssl_metode_paper_3_dataset.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
