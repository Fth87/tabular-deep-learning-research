"""Bundle the upstream-paper replication notebook for Kaggle."""

import json

import buat_notebook as nb

nb.cell("markdown", """
    # Replikasi paper tabular semi-supervised learning

    Notebook memakai kode penulis pada commit tertentu. Model, target, dan hyperparameter
    tidak diganti untuk membuat metode berjalan di tugas lain.

    | Metode | NHANES · ordinal | Pen Digits · 10 kelas | Superconductivity · regresi |
    |---|---|---|---|
    | SemiTabICL | Tidak ada eksperimen ordinal di paper | Arsitektur cocok untuk klasifikasi, tetapi checkpoint dan kode SemiTabICL belum ditemukan | Tidak ada eksperimen regresi di paper |
    | LoopTabFM | Di luar tugas biner kode resmi | Kode resmi hanya biner | TabPFNRegressor dipakai untuk pseudo-label biner ±1, tanpa algoritme regresi kontinu di paper |
    | MSOR | Kode MATLAB penulis dan pembentukan view NHANES belum tersedia dari sumber yang dicek | Di luar tugas ordinal paper | Di luar tugas ordinal paper |
    | CoGameReg | Kode regresi kontinu tidak menyediakan model ordinal | Di luar tugas regresi paper | Dijalankan dari kode resmi dengan data proyek dan protokol benchmark penulis |

    **Run default** menjalankan CoGameReg pada CSV mentah Superconductivity. Lampirkan
    `superconductivity.csv` sebagai Kaggle Input dan aktifkan Internet. GPU hanya
    diperlukan jika ingin menyalakan benchmark referensi LoopTabFM. Notebook menyimpan
    hasil per seed dan versi sumber. Opsi referensi menjalankan kode asli pada dataset
    penulis secara terpisah.

    CoGameReg pada Superconductivity adalah penerapan metode paper pada dataset baru.
    Split bawaan penulis mengambil 2.000 baris untuk pool train, memakai fraksi label
    2,5%, 5%, dan 10%, lalu menyisihkan 20% dari jatah label sebagai validasi.
    Regresor menerima 40, 80, atau 160 label asli per seed. Seed 42–51.
    Baris di luar pool train menjadi test. Split acaknya berbeda dari grouped split proyek.
    Kecocokan vektor fitur train dan test dicatat agar hasilnya bisa diinterpretasikan.

    Opsi LoopTabFM menjalankan commit resmi apa adanya dengan TabPFN 2.0.9.
    Kode resmi menyiapkan pool 40 baris tanpa label dan menambah hingga 10 per putaran.
    Angka keluaran opsi ini mereproduksi pengaturan kode resmi, yang perlu dibedakan
    dari angka tabel paper jika rincian jumlah baris tanpa label berbeda.

    [SemiTabICL](https://arxiv.org/html/2610.14989v1#A3.SS3) ·
    [LoopTabFM](https://arxiv.org/html/2506.15329v2#S5.SS2) ·
    [MSOR](https://www.sciencedirect.com/science/article/pii/S0950705126008804) ·
    [CoGameReg](https://arxiv.org/html/2610.12884v1#S4.SS1)
""")

nb.cell("code", """
    import hashlib
    import json
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    SUPERC_CSV = ""  # kosong = cari superconductivity.csv di /kaggle/input
    RUN_PROJECT_COGAME = True
    RUN_REFERENCE_COGAME = False  # benchmark 10 dataset resmi
    RUN_REFERENCE_LOOP = False  # benchmark biner OpenML resmi, GPU dianjurkan

    OUT = Path("/kaggle/working/hasil_replikasi_paper_ssl")
    CACHE = Path("/tmp/tabular_ssl_papers")
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    COGAME = ("https://github.com/ACE020215/CoGameReg.git", "592082f044d89c082958e385b51c624b0390b9ea")
    LOOP = ("https://github.com/xiaofengliu-water/LoopTabFM.git", "c29fb817ae74083c49b498c47c48c3eabcf01770")
    S2RMS = ("https://github.com/BetaCatPro/S2RMS.git", "316fb8159cfbbae53d316d78af0c2981ba616476")
    SUPER_HASH = "66999cfe1fcaaa97fe2a2cd31687fc444eb30234863cd56e874b9f5e5c235e03"

    def call(args, **kwargs):
        subprocess.run([str(a) for a in args], check=True, **kwargs)

    def checkout(name, source):
        url, commit = source
        root = CACHE / name
        if not (root / ".git").is_dir():
            call(["git", "init", "-q", root])
        head = subprocess.run(["git", "-C", root, "rev-parse", "--verify", "HEAD"],
                              text=True, capture_output=True).stdout.strip()
        if head != commit:
            call(["git", "-C", root, "fetch", "-q", "--depth", "1", url, commit])
            call(["git", "-C", root, "checkout", "-q", "--detach", commit])
        return root

    def python311(name, requirements):
        uv = shutil.which("uv")
        if uv is None:
            call([sys.executable, "-m", "pip", "install", "-q", "uv"])
            uv = shutil.which("uv")
        if uv is None:
            raise RuntimeError("Executable uv tidak ditemukan setelah instalasi.")
        env = CACHE / name
        executable = env / "bin" / "python"
        if not executable.is_file():
            call([uv, "venv", "--python", "3.11", env])
        call([uv, "pip", "install", "--python", executable, "-r", requirements])
        provenance = subprocess.check_output([uv, "pip", "freeze", "--python", executable], text=True)
        (OUT / f"{name}_packages.txt").write_text(provenance)
        return executable

    (OUT / "sources.json").write_text(json.dumps({"CoGameReg": COGAME, "LoopTabFM": LOOP, "S2RMS": S2RMS,
                                                 "superconductivity_sha256": SUPER_HASH}, indent=2))
""")

nb.cell("code", """
    if RUN_PROJECT_COGAME:
        candidates = [Path(SUPERC_CSV)] if SUPERC_CSV else sorted(Path("/kaggle/input").rglob("superconductivity.csv"))
        data_file = next((path for path in candidates
                          if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SUPER_HASH), None)
        if data_file is None:
            raise FileNotFoundError("Lampirkan superconductivity.csv mentah dari folder dataset proyek.")
    if RUN_PROJECT_COGAME or RUN_REFERENCE_COGAME:
        cogame_repo = checkout("cogamereg", COGAME)
        cogame_python = python311("env-cogamereg", cogame_repo / "requirements-lock.txt")
""")

nb.cell("code", '''
    if RUN_PROJECT_COGAME:
        runner = CACHE / "run_superconductivity.py"
        runner.write_text("""
    import csv
    import json
    import sys
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from sklearn.metrics import mean_squared_error

    repo, csv_path, out = map(Path, sys.argv[1:])
    sys.path.insert(0, str(repo))
    from run_benchmark import process_dataset_generic, model_zoo_ablation
    from cogamereg import CoGameReg_validation_data_benchmark

    raw = pd.read_csv(csv_path)
    if raw.columns[-1] != "critical_temp":
        raise ValueError("Kolom terakhir CSV harus critical_temp.")
    feature_hash = pd.util.hash_pandas_object(raw.drop(columns="critical_temp"), index=False)
    folder = out / "cogamereg_superconductivity"
    folder.mkdir(exist_ok=True)
    rows = []
    for ratio in (0.025, 0.05, 0.10):
        for seed in range(42, 52):
            name = f"labels_{int(ratio * 2000)}_seed_{seed}"
            checkpoint = folder / f"{name}.json"
            if checkpoint.is_file() and (folder / f"{name}.npz").is_file():
                rows.append(json.loads(checkpoint.read_text()))
                continue
            print(f"Superconductivity | ratio={ratio} | seed={seed}", flush=True)
            _, xu, xl, yl, _, _, train_idx, xt, yt, _, test_idx, xv, yv = process_dataset_generic(
                raw, target_col="critical_temp", label_ratio=ratio, n_train_num=2000, random_seed=seed
            )
            prediction = CoGameReg_validation_data_benchmark(
                data_l=xl, y=yl, data_u=xu, data_t=xt, model_zoo_config=model_zoo_ablation,
                ablation_mode="undecouple_shap", T=10, s=5, k=3, metric="euclidean",
                threshold=1e-4, prefer="mse", val_random_state=seed, k_per_labeled=3,
                alpha=0.2, beta=0.4,
            )
            # The upstream output indices refer to positions in the seeded, shuffled dataframe.
            shuffled = raw.sample(frac=1, random_state=seed).index.to_numpy()
            test_hash = feature_hash.iloc[shuffled[test_idx]]
            pool_ids = shuffled[len(test_idx):]
            overlap = int(test_hash.isin(feature_hash.iloc[pool_ids]).sum())
            mse = float(mean_squared_error(yt, prediction))
            record = {"ratio": ratio, "seed": seed, "n_labeled_fit": len(yl), "n_validation": len(yv),
                      "n_unlabeled": len(xu), "n_test": len(yt), "test_feature_matches_train_pool": overlap,
                      "test_mse": mse, "test_rmse": float(np.sqrt(mse))}
            np.savez_compressed(folder / f"{name}.npz", test_y=yt, pred_test=prediction, test_rows=shuffled[test_idx])
            temporary = checkpoint.with_suffix(".tmp")
            temporary.write_text(json.dumps(record, indent=2, allow_nan=False))
            temporary.replace(checkpoint)
            rows.append(record)

    with (folder / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for ratio, group in pd.DataFrame(rows).groupby("ratio"):
        print(f"{ratio:.1%} label | RMSE {group.test_rmse.mean():.4f} ± {group.test_rmse.std(ddof=0):.4f}")
    """.strip() + "\\n")
        environment = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        call([cogame_python, "-u", runner, cogame_repo, data_file, OUT], env=environment)
''')

nb.cell("code", """
    if RUN_REFERENCE_COGAME:
        s2rms = checkout("s2rms", S2RMS)
        for line in (cogame_repo / "data" / "SHA256SUMS").read_text().splitlines():
            if line.strip():
                _, relative_path = line.split(maxsplit=1)
                shutil.copy2(s2rms / relative_path, cogame_repo / relative_path)
        call([cogame_python, "scripts/verify_data.py"], cwd=cogame_repo)
        with (OUT / "cogamereg_reference.log").open("w") as log:
            call([cogame_python, "-u", "run_benchmark.py"], cwd=cogame_repo, stdout=log, stderr=subprocess.STDOUT)

    if RUN_REFERENCE_LOOP:
        loop_repo = checkout("looptabfm", LOOP)
        loop_python = python311("env-looptabfm", loop_repo / "requirements.txt")
        with (OUT / "looptabfm_reference.log").open("w") as log:
            call([loop_python, "-u", "looptabfm.py"], cwd=loop_repo, stdout=log, stderr=subprocess.STDOUT)
        shutil.copytree(loop_repo / "output", OUT / "looptabfm_reference", dirs_exist_ok=True)
""")

nb.cell("code", """
    from IPython.display import display

    scores = OUT / "cogamereg_superconductivity/scores.csv"
    if scores.is_file():
        import pandas as pd
        data = pd.read_csv(scores)
        display(data.groupby("ratio").agg(n_runs=("seed", "count"),
                mean_rmse=("test_rmse", "mean"), mean_mse=("test_mse", "mean"),
                max_test_feature_matches_train_pool=("test_feature_matches_train_pool", "max")))
    print(shutil.make_archive(str(OUT), "zip", OUT))
""")

notebook = {"cells": nb.cells, "metadata": {"kernelspec": {
    "display_name": "Python 3", "language": "python", "name": "python3"
}}, "nbformat": 4, "nbformat_minor": 5}
path = nb.NOTEBOOKS / "kaggle_replikasi_ssl_paper.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(path)
