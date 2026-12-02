"""Build the Kaggle notebook for SSR-RCUS heads on TabPFN."""

import base64
import gzip
import json
from textwrap import wrap

import buat_notebook as nb

nb.cell("markdown", """
    # SSR-RCUS dengan TabPFN 3.5

    TabPFN 3.5 menghasilkan embedding per baris. Bobot TabPFN dibekukan dan
    head eksternal dilatih. Untuk baris berlabel, embedding dibuat dengan lima fold
    out-of-fold. Setiap baris di-query dari konteks yang tidak memuat baris atau labelnya.
    Unlabeled, validation, dan test memakai konteks berisi subset train berlabel.
    Head menerima embedding dan fitur tabular yang distandardisasi dari subset label.

    | Head | Cara kerja | Objektif yang diuji |
    |---|---|---|
    | Linear | Prediktor linear atas fitur dan embedding | Supervised |
    | MLP | Dua layer trainable sebelum output | Semua objektif |
    | FT-Transformer | Satu token embedding TabPFN, satu token per fitur, dua layer attention | Semua objektif |
    | TabM | Delapan anggota TabM dengan fitur yang dirata-ratakan sebelum output | Semua objektif |

    **Supervised** memakai label asli. **RankUp** menambah konsistensi pasangan asli
    dan **RCUS** menggantinya dengan pasangan MixUp di representasi head.
    **RCUS berlabel** memakai MixUp yang sama pada subset berlabel saja untuk
    mengukur tambahan dari data tanpa label.
    **RCUS + angular** menambah rotasi cosine 0.3–0.5 sebelum MixUp pada view strong.
    ARC dan prediktor berbagi trunk trainable. RankUp dan RCUS memakai confidence 0.95
    untuk pseudo-label, dengan bobot labeled/unlabeled 0.2/1.0 untuk ranking.
    Dropout saat training memberi gangguan tambahan pada head yang menggunakannya.

    NHANES dan Superconductivity memakai supervised L1 dan loss ranking sesuai
    mekanisme SSR-RCUS. NHANES mempertahankan lima level dan QWK terkalibrasi.
    Superconductivity dinilai dengan MSE. Pen Digits memakai CE, pseudo-kelas dan
    soft-label MixUp seperti adaptasi tahap 6, dengan Macro-F1 sebagai metrik utama.
    FT-Transformer dan TabM di sini adalah adaptasi sebagai head TabPFN.
    [SSR-RCUS](https://ojs.aaai.org/index.php/AAAI/article/download/39487/43448) ·
    [TabPFN OOF](https://github.com/PriorLabs/tabpfn-extensions/blob/main/src/tabpfn_extensions/embedding/tabpfn_embedding.py) ·
    [FT-Transformer](https://arxiv.org/abs/2106.11959) ·
    [TabM](https://arxiv.org/abs/2410.24210)

    **TabPFN langsung** memakai subset label yang sama. **Blend selection** memilih
    head dan bobot campuran prediksi hanya dari validation-selection. Checkpoint
    dan ambang NHANES juga dipilih di bagian tersebut. Validation-audit dan test
    dipakai untuk pelaporan. Hasil menampilkan selisih berpasangan per subset.

    Lampirkan dataset tahap 7 yang berisi folder `label_01`, aktifkan GPU dan Internet,
    lalu **Run All**. Default **full** memuat 3 dataset × 3 fraksi label × 5 subset
    × 18 metode = **810 baris skor**. `pilot` memakai 1% label dengan lima subset.
    `smoke` memakai 1% label dan satu subset, dengan langkah training pendek.
    Simpan ZIP dari `/kaggle/working` untuk memperoleh skor, riwayat pemilihan
    checkpoint, prediksi, dan selisih. Gunakan output folder yang sama untuk
    melanjutkan subset yang belum selesai dalam workspace yang sama.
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
        "smoke": ([1], [42], 5),
        "pilot": ([1], [42, 101, 202, 303, 404], 400),
        "full": ([1, 10, 30], [42, 101, 202, 303, 404], 400),
    }
    MODE = MODE.strip().lower()
    percents, masks, steps = MODES[MODE]
    WORK = Path("/kaggle/working")
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1",
                      OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Aktifkan GPU di Settings Kaggle.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "tabpfn==10.2.0", "tabm==0.0.3"], check=True)
""")
sources = ("stage8_common.py", "tabpfn_konteks.py", "tabular_ssl_tandem.py", "tabpfn_ssr_rcus_heads.py")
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
            "--masks", *map(str, masks), "--steps", str(steps)]
    if WEIGHT_PATH:
        args.extend(("--weights", WEIGHT_PATH))
    packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    fingerprint = hashlib.sha256(json.dumps(args).encode())
    fingerprint.update(packages.encode())
    for name in source_files:
        fingerprint.update((WORK / name).read_bytes())
    OUT = WORK / f"hasil_tabpfn_ssr_rcus_heads_{MODE}_{fingerprint.hexdigest()[:10]}"
    OUT.mkdir(exist_ok=True)
    (OUT / "packages.txt").write_text(packages)
    try:
        subprocess.run([sys.executable, "-u", str(WORK / "tabpfn_ssr_rcus_heads.py"),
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
path = nb.NOTEBOOKS / "kaggle_tabpfn_ssr_rcus_heads.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
