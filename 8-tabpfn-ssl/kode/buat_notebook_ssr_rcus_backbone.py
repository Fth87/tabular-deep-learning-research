"""Build the Stage 6 SSR-RCUS notebook with a TabPFN backbone."""

import argparse
import ast
import hashlib
import json

import buat_notebook as nb

parser = argparse.ArgumentParser(description=__doc__)
variant = parser.add_mutually_exclusive_group()
variant.add_argument("--head-only", action="store_true")
variant.add_argument("--regression-only", action="store_true")
options = parser.parse_args()
head_only = options.head_only
scope = "head" if head_only else "backbone"

intro = """
    # SSR-RCUS tahap 6 dengan TabPFN 3.5

    Notebook ini menjalankan fungsi train step, ARC, MixUp, CE dan masking
    langsung dari kode rilis SSR-RCUS yang dipakai tahap 6. TabPFN 3.5
    menggantikan TabM sebagai model. Backbone dan decoder bawaan TabPFN ikut
    di-fine-tune. Pada NHANES dan Superconductivity, ARC resmi membaca embedding
    kueri dan ikut dilatih. Pada Pen Digits, notebook memakai cabang nominal
    SSR-RCUS-CLS yang sudah ada di tahap 6 dengan CE, pseudo-kelas, dan soft-label
    MixUp. Decoder klasifikasi bawaan TabPFN juga membaca embedding hasil MixUp.
    View weak dan strong memakai fitur asli seperti varian `rcus` tahap 6.

    Resep tahap 6 memakai L1, batch berlabel 32 dan tanpa label 224, AdamW
    dengan learning rate 0,002 dan weight decay 0,0003, EMA 0,999, serta
    12.000 langkah. Evaluasi tiap 100 langkah. Checkpoint dipilih dengan
    MAE validasi untuk NHANES dan Superconductivity, atau Macro-F1 validasi
    untuk Pen Digits. Setiap run hanya menjalankan TabPFN + SSR-RCUS. Hasil
    TabPFN langsung dan SSR-RCUS TabM bisa diambil dari run lama saat analisis.

    TabPFN membutuhkan pasangan context dan query. Adapter mengambil context
    dari train berlabel dan menjadikannya terpisah dari batch query. Lima fold
    bergiliran untuk menentukan sumber query berlabel. Default context training
    dibatasi 64 baris untuk Kaggle. Ubah `TRAIN_CONTEXT_ROWS = 0` untuk memakai
    seluruh fold konteks jika VRAM cukup. Evaluasi memakai seluruh train berlabel.
    Batas konteks dan sampling episodik adalah bagian adapter model.

    ## Jalankan di Kaggle

    Lampirkan dataset tahap 7 dan aktifkan GPU dan Internet. Default `full`
    menjalankan NHANES, Pen Digits, dan Superconductivity pada **1% label**
    dengan seed **42, 123, dan 456**. Masing-masing dari sembilan kombinasi
    memakai 12.000 langkah. Set `LABEL_PERCENTS = [1, 10, 30]` untuk semua
    fraksi. `smoke` memakai dua langkah per kombinasi. Jika waktu sesi
    terbatas, jalankan sebagian kombinasi dengan mengubah daftar dataset,
    fraksi, atau seed. Checkpoint memungkinkan melanjutkan di workspace sama.

    [Kode SSR-RCUS](https://github.com/changchunli/SSR-RCUS/tree/e79e53f7555d188435869d24e700ec7fe45cca33) ·
    [Paper](https://doi.org/10.1609/aaai.v40i28.39487)
"""
if head_only:
    intro = intro.replace("dengan TabPFN 3.5", "dengan TabPFN 3.5 beku", 1)
    intro = intro.replace(
        "    menggantikan TabM sebagai model. Backbone dan decoder bawaan TabPFN ikut\n"
        "    di-fine-tune. Pada NHANES dan Superconductivity, ARC resmi membaca embedding\n"
        "    kueri dan ikut dilatih. Pada Pen Digits, notebook memakai cabang nominal\n",
        "    menggantikan TabM sebagai model. Backbone TabPFN dibekukan. Decoder bawaan\n"
        "    dilatih, bersama ARC resmi untuk NHANES dan Superconductivity. ARC dan\n"
        "    decoder membaca embedding beku melalui jalur terpisah, jadi loss ranking\n"
        "    hanya memperbarui ARC. Decoder regresi belajar dari label asli.\n"
        "    Pada Pen Digits, notebook memakai cabang nominal\n",
    )
    intro = intro.replace("Checkpoint memungkinkan melanjutkan di workspace sama.",
                          "Checkpoint menyimpan bobot head dan memungkinkan resume di workspace sama.")
if options.regression_only:
    intro = """
        # SSR-RCUS regresi tahap 6 dengan TabPFN 3.5

        TabPFN 3.5 menggantikan TabM. Prediksi memakai decoder regresi bawaan
        TabPFN. ARC resmi membaca embedding TabPFN. Backbone, decoder regresi,
        dan ARC ikut dilatih sebagaimana encoder, prediktor, dan ARC dilatih
        bersama pada SSR-RCUS. Train step, loss, MixUp, dan masking berasal
        langsung dari kode SSR-RCUS pada commit yang digunakan tahap 6. View
        weak dan strong memakai fitur asli sebagaimana varian `rcus` tahap 6.

        Resep tahap 6 memakai L1, batch berlabel 32 dan tanpa label 224, AdamW
        dengan learning rate 0,002 dan weight decay 0,0003, EMA 0,999, serta
        12.000 langkah. Checkpoint dipilih tiap 100 langkah dengan MAE validasi.
        Baseline TabPFN langsung dan TabM dapat diambil dari hasil sebelumnya.

        Adapter TabPFN memisahkan baris berlabel menjadi konteks dan kueri.
        Konteks pelatihan dibatasi 64 baris untuk Kaggle. Set
        `TRAIN_CONTEXT_ROWS = 0` untuk seluruh fold konteks jika VRAM cukup.
        Evaluasi memakai seluruh subset train berlabel sebagai konteks.

        Lampirkan dataset tahap 7 dan aktifkan GPU serta Internet. Default
        `full` menjalankan **NHANES dan Superconductivity**, 1% label, dengan
        seed 42, 123, dan 456. Pen Digits adalah tugas klasifikasi nominal.
        Set `LABEL_PERCENTS = [1, 10, 30]` untuk semua fraksi label. `smoke`
        menjalankan dua langkah per kombinasi. Checkpoint melanjutkan training
        apabila sel dijalankan ulang di workspace yang sama.

        [Kode SSR-RCUS](https://github.com/changchunli/SSR-RCUS/tree/e79e53f7555d188435869d24e700ec7fe45cca33) ·
        [Paper](https://doi.org/10.1609/aaai.v40i28.39487)
    """
nb.cell("markdown", intro)
setup = """
    import hashlib
    import json
    import os
    import subprocess
    import sys
    import zipfile
    from itertools import product
    from pathlib import Path

    MODE = "full"
    DATASETS = ["nhanes", "pendigits", "superconductivity"]
    LABEL_PERCENTS = [1]  # dapat berisi 1, 10, 30
    SEEDS = [42, 123, 456]
    TRAIN_CONTEXT_ROWS = 64
    QUERY_CHUNK = 256
    DATA_DIR = ""
    WEIGHT_PATH = ""

    STEPS = {"full": 12000, "smoke": 2}[MODE]
    WORK = Path("/kaggle/working")
    WORK.mkdir(parents=True, exist_ok=True)
    COMMIT = "e79e53f7555d188435869d24e700ec7fe45cca33"
    REPO = Path("/tmp/ssr_rcus_original") / COMMIT
    REPO.parent.mkdir(exist_ok=True)
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1", TABPFN_MODEL_CACHE_SIZE="0",
                      OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Aktifkan GPU di Settings Kaggle.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn==10.2.0"], check=True)
    if not (REPO / ".git").is_dir():
        subprocess.run(["git", "init", "-q", str(REPO)], check=True)
    found = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--verify", "HEAD"],
                           capture_output=True, text=True).stdout.strip()
    if found != COMMIT:
        url = "https://github.com/changchunli/SSR-RCUS.git"
        subprocess.run(["git", "-C", str(REPO), "fetch", "-q", "--depth", "1", url, COMMIT], check=True)
        subprocess.run(["git", "-C", str(REPO), "checkout", "-q", "--detach", COMMIT], check=True)
"""
if options.regression_only:
    setup = setup.replace('["nhanes", "pendigits", "superconductivity"]', '["nhanes", "superconductivity"]')
nb.cell("code", setup)
sources = ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_ssr_rcus_backbone.py")
for name in sources:
    nb.writefile(name)
project = nb.HERE.parents[1]
if not options.regression_only:
    stage6_source = (project / "6-ssr-rcus/tabular_rcus.py").read_text()
    stage6_methods = {"TabularCls": ("weak_targets",), "TabularRCUSCls": ("class_mixup", "train_step")}
    class_sources = []
    for node in ast.parse(stage6_source).body:
        if isinstance(node, ast.ClassDef) and node.name in stage6_methods:
            methods = [ast.get_source_segment(stage6_source, item) for item in node.body
                       if isinstance(item, ast.FunctionDef) and item.name in stage6_methods[node.name]]
            class_sources.append(f"class {node.name}:\n" + "\n\n".join("    " + src for src in methods))
    nb.cell("code", "%%writefile /kaggle/working/ssr_rcus_cls_stage6.py\n" + "\n\n\n".join(class_sources))
    sources = (*sources, "ssr_rcus_cls_stage6.py")
split_hashes = {}
datasets = ("nhanes", "superconductivity") if options.regression_only else ("nhanes", "pendigits", "superconductivity")
for dataset in datasets:
    for percent in (1, 10, 30):
        root = project / "5-augmentasi-latent/data" / f"label_{percent:02d}" / dataset
        split_hashes[dataset, percent] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in sorted(root.iterdir()) if p.suffix in (".json", ".npz")}
archive_method = "regresi" if options.regression_only else ("head_only" if head_only else "backbone")
nb.cell("code", f"SCOPE = {scope!r}\nARCHIVE_METHOD = {archive_method!r}\nsource_files = {sources!r}\nsplit_hashes = {split_hashes!r}")
nb.cell("code", """
    combinations = list(product(DATASETS, LABEL_PERCENTS, SEEDS))
    if not combinations or len(combinations) != len(set(combinations)):
        raise ValueError("Isi dataset, fraksi, dan seed tanpa duplikasi.")
    required = ("manifest.json", "train_labeled.npz", "train_unlabeled.npz", "validation.npz", "test.npz")
    data_dirs = {}
    for dataset, percent in dict.fromkeys((d, p) for d, p, s in combinations):
        label = f"label_{percent:02d}"
        roots = [Path(DATA_DIR) / label] if DATA_DIR else sorted(Path("/kaggle/input").rglob(label))
        expected = split_hashes[dataset, percent]
        data = next((root.parent for root in roots if all((root / dataset / f).is_file() and
                    hashlib.sha256((root / dataset / f).read_bytes()).hexdigest() == expected[f]
                    for f in required)), None)
        if data is None:
            raise FileNotFoundError(f"Lampirkan data tahap 7 yang berisi {label}/{dataset}.")
        data_dirs[dataset, percent] = data
    inputs_hash = hashlib.sha256()
    for name in source_files:
        inputs_hash.update((WORK / name).read_bytes())
    jobs = []
    suite_hash = inputs_hash.copy()
    prefix = f"hasil_ssr_rcus_tabpfn_{ARCHIVE_METHOD}"
    for dataset, percent, seed in combinations:
        args = ["--data", str(data_dirs[dataset, percent]), "--repo", str(REPO), "--dataset", dataset,
                "--percent", str(percent), "--seed", str(seed), "--steps", str(STEPS), "--context",
                str(TRAIN_CONTEXT_ROWS), "--chunk", str(QUERY_CHUNK)]
        if dataset == "pendigits":
            args.extend(("--stage6-cls", str(WORK / "ssr_rcus_cls_stage6.py")))
        if SCOPE == "head":
            args.extend(("--scope", SCOPE))
        if WEIGHT_PATH:
            args.extend(("--weights", WEIGHT_PATH))
        encoded = json.dumps(args).encode()
        job_hash = inputs_hash.copy()
        job_hash.update(encoded)
        suite_hash.update(encoded)
        out = WORK / f"{prefix}_{MODE}_{dataset}_{percent:02d}_s{seed}_{job_hash.hexdigest()[:8]}"
        jobs.append((out, args))
    ARCHIVE = WORK / f"{prefix}_{MODE}_{suite_hash.hexdigest()[:8]}.zip"

    def export():
        temporary = ARCHIVE.with_suffix(".tmp")
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for out, _ in jobs:
                for file in sorted(out.glob("*")):
                    if file.suffix in (".json", ".npz"):
                        z.write(file, arcname=f"{out.name}/{file.name}")
        temporary.replace(ARCHIVE)

    failures = []
    for out, args in jobs:
        print(out.name, flush=True)
        if not (out / "tabpfn_ssr_rcus.json").is_file():
            status = subprocess.run([sys.executable, "-u", str(WORK / "tabpfn_ssr_rcus_backbone.py"),
                                     "--out", str(out), *args], cwd=WORK)
            if status.returncode != 0:
                failures.append(out.name)
        if (out / "tabpfn_ssr_rcus.json").is_file():
            (out / "training_state.pt").unlink(missing_ok=True)
        export()
        print(ARCHIVE)
    if failures:
        raise RuntimeError(f"Run gagal: {', '.join(failures)}. Run yang selesai tersedia di ZIP.")
""")
nb.cell("code", """
    import pandas as pd

    rows = []
    for (dataset, percent, seed), (out, _) in zip(combinations, jobs, strict=True):
        path = out / "tabpfn_ssr_rcus.json"
        if path.is_file():
            result = json.loads(path.read_text())["scores"]
            rows.extend({"dataset": dataset, "percent": percent, "seed": seed, "split": split, **metrics}
                        for split, metrics in result.items())
    display(pd.DataFrame(rows))
""")
filename = f"kaggle_ssr_rcus_tabpfn_{archive_method}.ipynb"
path = nb.NOTEBOOKS / filename
notebook = {"cells": nb.cells, "metadata": {"accelerator": "GPU", "kernelspec": {
    "display_name": "Python 3", "language": "python", "name": "python3"}},
    "nbformat": 4, "nbformat_minor": 5}
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
