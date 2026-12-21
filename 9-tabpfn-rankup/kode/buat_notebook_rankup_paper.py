"""Generate the standalone Kaggle notebook with embedded project sources."""
import base64
import io
import json
from pathlib import Path
from textwrap import dedent, indent
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
STAGE8 = HERE.parents[1] / "8-tabpfn-ssl" / "kode"
UPSTREAM_SOURCE = HERE.parents[1] / "referensi" / "Semi-Supervised-Regression"
cells = []


def cell(kind, source):
    item = dict(cell_type=kind, id=f"stage9-paper-{len(cells):02}", metadata={},
                source=dedent(source).strip().splitlines(keepends=True))
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    cells.append(item)


cell("markdown", """
# Tahap 9 · TabPFN dengan RankUp dan RDA dari paper

Notebook menjalankan implementasi training step resmi Huang dkk., NeurIPS 2024,
dengan backbone dan decoder regresi asli TabPFN 3.5. Head ARC resmi menerima
representasi ICL. ARC dan loss regresi dapat memperbarui jalur TabPFN yang sama.
Sumber resmi disertakan dari commit yang dipatok. View weak dan strong menerima
fitur tabular yang sama. Tidak ada MLP student eksternal.

**Input tunggal:** ekstrak tahap9_kaggle_4_dataset.zip dan pasang foldernya
sebagai dataset Kaggle. Folder berisi split NHANES dan Superconductivity serta
Wine Quality Red dan Elevators SSDKL. Aktifkan GPU dan Internet.

**Full:** empat dataset, 1/10/30% label, tiga seed, lima metode (180 skor).
Default 3.072 langkah adalah jadwal Kaggle. Tabel 8 paper memakai 262.144
langkah untuk UTKFace; atur STEPS_OVERRIDE untuk jadwal tersebut jika diperlukan.
Mode pilot dan smoke membantu membatasi biaya.
""")
cell("code", """
import os
import subprocess
import sys
from pathlib import Path

WORK = Path("/kaggle/working")
MODE = "full"  # full, pilot, smoke
DATA_DIR = ""  # opsional: root yang langsung memuat label_01/
RAW_DIR = "/kaggle/input"
WEIGHTS = ""  # opsional: path checkpoint TabPFN 3.5
DATASETS = ("nhanes", "superconductivity", "wine_quality_red", "elevators_ssdkl")
RUN_ID = "v1"
STEPS_OVERRIDE = None
QUERY_CHUNK = 256
TRAIN_CONTEXT = 64
SAVE_CHECKPOINTS = False
PERCENT_OVERRIDE = None  # contoh: ("1",)
SEED_OVERRIDE = None  # contoh: ("42",)

settings = {
    "full": (("1", "10", "30"), ("42", "123", "456"), 3072),
    "pilot": (("1",), ("42", "123", "456"), 3072),
    "smoke": (("1",), ("42",), 1025),
}
percents, seeds, default_steps = settings[MODE]
percents = PERCENT_OVERRIDE or percents\nseeds = SEED_OVERRIDE or seeds\nSTEPS = default_steps if STEPS_OVERRIDE is None else STEPS_OVERRIDE
OUT = WORK / f"tahap9_rankup_paper_{MODE}_{RUN_ID}"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1")
""")

cell("markdown", """
## Kode pendukung

Cell implementasi panjang di bawah disembunyikan pada tampilan Viewer Kaggle agar konfigurasi dan eksekusi mudah ditemukan. Klik **Show code** pada cell jika perlu melihat atau mengeditnya.
""")

for source in (STAGE8 / "stage8_common.py", STAGE8 / "tabpfn_konteks.py",
               HERE / "rankup_paper_tabpfn.py"):
    cell("code", f"%%writefile /kaggle/working/{source.name}\n{source.read_text()}")
    cells[-1]["metadata"]["_kg_hide-input"] = True

paths = [
    "LICENSE",
    "semilearn/core/hooks/hook.py",
    "semilearn/core/criterions/cross_entropy.py",
    "semilearn/core/criterions/cls_consistency.py",
    "semilearn/core/criterions/consistency.py",
    "semilearn/algorithms/hooks/masking.py",
    "semilearn/algorithms/hooks/pseudo_label.py",
    "semilearn/nets/utils.py",
    "semilearn/algorithms/rankup/rankup.py",
    "semilearn/algorithms/rankup/rankup_net.py",
    "semilearn/algorithms/rankuprda/rankuprda.py",
    "semilearn/algorithms/rankuprda/rankup_net.py",
    "semilearn/algorithms/rankuprda/rda.py",
    "semilearn/algorithms/rda/rda.py",
    "semilearn/algorithms/rda/utils.py",
    "semilearn/core/utils/misc.py",
    "semilearn/core/utils/build.py",
    "config/classic_cv/rankup/rankup_utkface_lb50_s0.yaml",
    "config/classic_cv/rda/rda_utkface_lb50_s0.yaml",
    "config/classic_cv/rankuprda/rankuprda_utkface_lb50_s0.yaml",
]

bundle = io.BytesIO()
with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
    for relative in paths:
        archive.writestr(relative, (UPSTREAM_SOURCE / relative).read_bytes())

cell("code", "OFFICIAL_ZIP_B64 = " + repr(base64.b64encode(bundle.getvalue()).decode("ascii")))
cells[-1]["metadata"]["_kg_hide-input"] = True
cell("markdown", "## Jalankan training dan simpan ZIP hasil")
cell("code", """
import base64
import io
import shutil
from zipfile import ZipFile

UPSTREAM = "7ed6d267783d9dc8f99ae8188b126d125bf3ab79"
PROVENANCE = OUT / "provenance"
SOURCE = PROVENANCE / "rankup_official"
LOG = OUT / "console.log"


def run_logged(command):
    with LOG.open("a", buffering=1) as log:
        log.write(f"\\n> {' '.join(map(str, command))}\\n")
        with subprocess.Popen(command, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", bufsize=1) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)


archive = WORK / f"hasil_{OUT.name}.zip"
try:
    with ZipFile(io.BytesIO(base64.b64decode(OFFICIAL_ZIP_B64))) as official_zip:
        official_zip.extractall(SOURCE)
    (PROVENANCE / "upstream_commit.txt").write_text(UPSTREAM + "\\n")
    for name in ("rankup_paper_tabpfn.py", "stage8_common.py", "tabpfn_konteks.py"):
        shutil.copy2(WORK / name, PROVENANCE / name)
    run_logged([sys.executable, "-m", "pip", "install", "tabpfn==10.2.0"])
    with (PROVENANCE / "pip-freeze.txt").open("w") as freeze:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=freeze, check=True, cwd=WORK)
    run_logged([sys.executable, "-c", "import torch; assert torch.cuda.is_available(), 'Enable GPU in Kaggle'"])
    command = [
        sys.executable, "-u", str(WORK / "rankup_paper_tabpfn.py"), "--out", str(OUT),
        "--upstream", str(SOURCE), "--raw", RAW_DIR, "--dataset", *DATASETS,
        "--percent", *percents, "--seed", *seeds, "--steps", str(STEPS), "--chunk", str(QUERY_CHUNK),\n        "--context", str(TRAIN_CONTEXT),
    ]
    if DATA_DIR:
        command += ["--data", DATA_DIR]
    if WEIGHTS:
        command += ["--weights", WEIGHTS]
    run_logged(command)
finally:
    shutil.make_archive(str(archive.with_suffix("")), "zip", root_dir=OUT)
    print(f"ZIP hasil (termasuk hasil parsial bila run gagal): {archive}", flush=True)
""")

notebook = dict(cells=cells, nbformat=4, nbformat_minor=5, metadata={
    "accelerator": "GPU",
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "file_extension": ".py"},
})
grid = notebook
grid["cells"][0]["source"] = dedent("""
# Tahap 9 · Grid weak dan strong untuk TabPFN RankUp + distilasi

Student TabPFN 3.5 dilatih dengan RankUp dan loss distilasi dari teacher TabPFN
3.5 beku. Noise Gaussian diterapkan pada embedding ICL student. Setiap weak
(0,1 / 0,2 / 0,3 / 0,4 / 0,5) dipasangkan dengan setiap strong
(0,6 / 0,7 / 0,8 / 0,9). Ada 20 pasangan per dataset dan 80 run total.

Tahap ini memakai seed 42, 1% label, dan 512 langkah per pasangan. Bandingkan
QWK terkalibrasi untuk NHANES dan Wine Quality Red, serta MSE untuk
Superconductivity dan Elevators SSDKL. Semua skor berasal dari validasi.

Pasang dataset dari `tahap9_kaggle_4_dataset.zip` dan aktifkan GPU serta Internet.
Gunakan `SMOKE = True` untuk mencoba satu pasangan per dataset selama 8 langkah.
Unduh ZIP hasil yang berisi `validation_grid.csv`, prediksi validasi, dan log.
Bobot EMA disimpan jika `SAVE_CHECKPOINTS = True`. Cek kapasitas output Kaggle
sebelum mengaktifkannya untuk grid penuh.
Gunakan konfigurasi yang sama untuk melanjutkan jika folder hasil masih ada.
""").strip().splitlines(keepends=True)
grid["cells"][1]["source"] = dedent("""
import os
import subprocess
import sys
from pathlib import Path

WORK = Path("/kaggle/working")
DATA_DIR = ""
RAW_DIR = "/kaggle/input"
WEIGHTS = ""
DATASETS = ("nhanes", "superconductivity", "wine_quality_red", "elevators_ssdkl")
RUN_ID = "v3_rankup_distill"
SMOKE = False
STEPS = 8 if SMOKE else 512
SAVE_CHECKPOINTS = False
QUERY_CHUNK = 256
TRAIN_CONTEXT = 64
PARALLEL_GPUS = 2

DATASET_TAG = "-".join(DATASETS)
MODE = "smoke" if SMOKE else "full"
OUT = WORK / f"tahap9_rankup_noise_grid_{MODE}_{DATASET_TAG}_{RUN_ID}"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1")
""").strip().splitlines(keepends=True)
run_cell = grid["cells"][-1]
code = "".join(run_cell["source"]).replace(
    '"--percent", *percents, "--seed", *seeds,',
    '"--noise-grid", "--method", "rankup_distill", "--distill-weight", "1.0", "--percent", "1", "--seed", "42",',
).replace('"--context", str(TRAIN_CONTEXT),', '"--context", str(TRAIN_CONTEXT), "--parallel-gpus", str(PARALLEL_GPUS),')
code = code.replace("    run_logged(command)\nfinally:", """    if SMOKE:
        command += ["--grid-smoke"]
    if SAVE_CHECKPOINTS:
        command += ["--save-checkpoints"]
    run_logged(command)
finally:""")
run_cell["source"] = code.splitlines(keepends=True)
grid_path = HERE.parent / "notebook" / "kaggle_tabpfn_rankup_noise_grid.ipynb"
grid_path.write_text(json.dumps(grid, ensure_ascii=False, indent=1) + "\n")
print(grid_path)

# One uploadable Kaggle notebook per latent augmentation. Each notebook supports
# both validation-grid search and the three-seed final run.
import copy

NOTEBOOK_OPS = (
    "gaussian", "zero_out", "scarf", "tabcutmix", "dropout", "angular",
    "tabcutmix_plus", "range_limited",
)
OPERATOR_NOTES = {
    "gaussian": "Noise Gaussian relatif terhadap simpangan baku dimensi latent.",
    "zero_out": "Menolkan dimensi latent yang terpilih.",
    "scarf": "Mengganti dimensi latent dengan nilai dari baris lain dalam batch.",
    "tabcutmix": "Mengganti dimensi latent dengan donor yang berada pada kelompok target teacher yang sama.",
    "dropout": "Dropout pada dimensi latent.",
    "angular": "Rotasi latent dengan cosine weak tinggi dan strong rendah.",
    "tabcutmix_plus": "Adaptasi latent: kelompok dimensi berkorelasi dicampur dengan donor sekelompok target teacher.",
    "range_limited": "Adaptasi latent: nilai dimensi disampel dari salah satu dari empat rentang kuantil batch training.",
}

for operator in NOTEBOOK_OPS:
    book = copy.deepcopy(grid)
    book["cells"][0]["source"] = dedent(f"""
    # Tahap 9 · RankUp-distilasi + {operator}

    Notebook ini menjalankan TabPFN 3.5 native sebagai student dengan RankUp dan
    distilasi dari teacher TabPFN beku. Augmentasi **{operator}** dipasang pada
    representasi latent sebelum decoder. {OPERATOR_NOTES[operator]}

    Atur `PHASE = "search"` untuk mencari weak/strong dengan validation, atau
    `PHASE = "final"` untuk menjalankan tiga seed setelah melampirkan CSV grid
    hasil pencarian sebagai input Kaggle. Pilih satu persentase label per sesi.
    Semua empat dataset diproses. Aktifkan GPU T4 x2 dan Internet.
    """).strip().splitlines(keepends=True)
    book["cells"][1]["source"] = dedent(f"""
    import os
    import subprocess
    import sys
    from pathlib import Path

    WORK = Path("/kaggle/working")
    PHASE = "search"  # search atau final
    PERCENT = 1  # jalankan 1, lalu 10, lalu 30
    GRID_RESULTS = ""  # final: path ZIP hasil pencarian operator ini
    FINAL_SEEDS = ("42", "123", "456")
    DATA_DIR = ""
    RAW_DIR = "/kaggle/input"
    DATA_ARCHIVES = list(Path(RAW_DIR).rglob("tahap9_kaggle_4_dataset.zip"))
    if len(DATA_ARCHIVES) > 1:
        raise ValueError("Ada lebih dari satu tahap9_kaggle_4_dataset.zip di input Kaggle")
    if DATA_ARCHIVES:
        DATA_ARCHIVE = DATA_ARCHIVES[0]
        DATA_DIR = str(WORK / "rankup_data")
        Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
        subprocess.run(["unzip", "-oq", str(DATA_ARCHIVE), "-d", DATA_DIR], check=True)
        RAW_DIR = DATA_DIR
    WEIGHTS = ""
    DATASETS = ("nhanes", "superconductivity", "wine_quality_red", "elevators_ssdkl")
    OPERATOR = "{operator}"
    RUN_ID = "v1"
    SMOKE = False  # search saja: satu pasangan, delapan langkah
    STEPS = 8 if SMOKE else (512 if PHASE == "search" else 3072)
    DISTILL_WEIGHT = 1.0
    QUERY_CHUNK = 256
    TRAIN_CONTEXT = 64
    PARALLEL_GPUS = 2
    SAVE_CHECKPOINTS = False

    if PHASE not in ("search", "final"):
        raise ValueError("PHASE harus search atau final")
    if PHASE == "final" and not GRID_RESULTS:
        raise ValueError("Isi GRID_RESULTS dengan path ZIP hasil pencarian sebelum PHASE=final")
    if PHASE == "final" and str(GRID_RESULTS).lower().endswith(".zip"):
        from zipfile import ZipFile
        GRID_DIR = WORK / "grid_input"
        GRID_DIR.mkdir(parents=True, exist_ok=True)
        with ZipFile(GRID_RESULTS) as archive:
            archive.extractall(GRID_DIR)
        GRID_CSVS = list(GRID_DIR.rglob("validation_grid.csv"))
        if len(GRID_CSVS) != 1:
            raise ValueError(f"ZIP hasil harus berisi tepat satu validation_grid.csv, ditemukan {{len(GRID_CSVS)}}")
        GRID_RESULTS = str(GRID_CSVS[0])
    MODE = f"{{PHASE}}_{{OPERATOR}}_label{{PERCENT:02}}_{{RUN_ID}}"
    OUT = WORK / f"tahap9_{{MODE}}"
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1")
    """).strip().splitlines(keepends=True)

    run_cell = book["cells"][-1]
    code = "".join(run_cell["source"])
    start, end = code.index("    command = ["), code.index("    if DATA_DIR:", code.index("    command = ["))
    command_block = indent(dedent("""
        command = [
            sys.executable, "-u", str(WORK / "rankup_paper_tabpfn.py"),
            "--out", str(OUT), "--upstream", str(SOURCE), "--raw", RAW_DIR,
            "--dataset", *DATASETS, "--method", "rankup_distill", "--latent-op", OPERATOR,
            "--distill-weight", str(DISTILL_WEIGHT), "--percent", str(PERCENT),
            "--steps", str(STEPS), "--chunk", str(QUERY_CHUNK), "--context", str(TRAIN_CONTEXT),
            "--parallel-gpus", str(PARALLEL_GPUS),
        ]
        if PHASE == "search":
            command += ["--noise-grid", "--seed", "42"]
            if SMOKE:
                command += ["--grid-smoke"]
        else:
            command += ["--grid-results", GRID_RESULTS, "--seed", *FINAL_SEEDS]
        if SAVE_CHECKPOINTS:
            command += ["--save-checkpoints"]
    """).strip(), "    ") + "\n"
    code = code[:start] + command_block + code[end:]
    run_cell["source"] = code.splitlines(keepends=True)
    destination = HERE.parent / "notebook" / "rankup_distill"
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"kaggle_rankup_distill_{operator}.ipynb"
    path.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n")
    print(path)

data_archive = HERE.parent / "tahap9_kaggle_4_dataset.zip"
(HERE.parent / "notebook" / "rankup_distill" / data_archive.name).write_bytes(data_archive.read_bytes())

# One-run notebooks for 10% and 30%. Each notebook searches weak/strong values,
# then immediately trains the selected setup with all three final seeds.
all_in_one = HERE.parent / "notebook" / "rankup_distill_10_30"
all_in_one.mkdir(parents=True, exist_ok=True)
for percent in (10, 30):
    for operator in NOTEBOOK_OPS:
        book = json.loads((HERE.parent / "notebook" / "rankup_distill" /
                           f"kaggle_rankup_distill_{operator}.ipynb").read_text())
        book["cells"][0]["source"] = dedent(f"""
        # Tahap 9 · RankUp-distilasi {operator} · label {percent}%

        Jalankan notebook ini sekali: ia mencari weak/strong pada validation,
        lalu otomatis melatih konfigurasi terpilih dengan seed 42, 123, dan 456.
        Satu operator dijalankan untuk empat dataset. Aktifkan GPU T4 x2 dan Internet.
        """).strip().splitlines(keepends=True)
        book["cells"][1]["source"] = dedent(f"""
        import os
        import subprocess
        import sys
        from pathlib import Path

        WORK = Path("/kaggle/working")
        PERCENT = {percent}
        RUN_ID = "all_label{percent}_v1"
        OPERATOR = "{operator}"
        SEARCH_STEPS = 512
        FINAL_STEPS = 3072
        FINAL_SEEDS = ("42", "123", "456")
        DISTILL_WEIGHT = 1.0
        QUERY_CHUNK = 256
        TRAIN_CONTEXT = 64
        PARALLEL_GPUS = 2
        SAVE_CHECKPOINTS = False
        DATA_DIR = ""
        RAW_DIR = "/kaggle/input"
        DATA_ARCHIVES = list(Path(RAW_DIR).rglob("tahap9_kaggle_4_dataset.zip"))
        if len(DATA_ARCHIVES) > 1:
            raise ValueError("Ada lebih dari satu tahap9_kaggle_4_dataset.zip di input Kaggle")
        if DATA_ARCHIVES:
            DATA_DIR = str(WORK / "rankup_data")
            Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
            subprocess.run(["unzip", "-oq", str(DATA_ARCHIVES[0]), "-d", DATA_DIR], check=True)
            RAW_DIR = DATA_DIR
        WEIGHTS = ""
        DATASETS = ("nhanes", "superconductivity", "wine_quality_red", "elevators_ssdkl")
        OUT = WORK / f"tahap9_rankup_distill_{{OPERATOR}}_label{{PERCENT:02}}_{{RUN_ID}}"
        SEARCH_OUT = OUT / "search"
        FINAL_OUT = OUT / "final"
        SEARCH_OUT.mkdir(parents=True, exist_ok=True)
        FINAL_OUT.mkdir(parents=True, exist_ok=True)
        os.environ.update(TABPFN_NO_BROWSER="1", TABPFN_DISABLE_TELEMETRY="1")
        """).strip().splitlines(keepends=True)

        runner = dedent("""
        import base64
        import io
        import shutil
        from zipfile import ZipFile

        UPSTREAM = "7ed6d267783d9dc8f99ae8188b126d125bf3ab79"
        PROVENANCE = OUT / "provenance"
        SOURCE = PROVENANCE / "rankup_official"
        LOG = OUT / "console.log"

        def run_logged(command):
            with LOG.open("a", buffering=1) as log:
                log.write(f"\\n> {' '.join(map(str, command))}\\n")
                with subprocess.Popen(command, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, errors="replace", bufsize=1) as proc:
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                if proc.returncode:
                    raise subprocess.CalledProcessError(proc.returncode, command)

        archive = WORK / f"hasil_{OUT.name}.zip"
        try:
            with ZipFile(io.BytesIO(base64.b64decode(OFFICIAL_ZIP_B64))) as official_zip:
                official_zip.extractall(SOURCE)
            (PROVENANCE / "upstream_commit.txt").write_text(UPSTREAM + "\\n")
            for name in ("rankup_paper_tabpfn.py", "stage8_common.py", "tabpfn_konteks.py"):
                shutil.copy2(WORK / name, PROVENANCE / name)
            run_logged([sys.executable, "-m", "pip", "install", "tabpfn==10.2.0"])
            with (PROVENANCE / "pip-freeze.txt").open("w") as freeze:
                subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=freeze, check=True, cwd=WORK)
            run_logged([sys.executable, "-c", "import torch; assert torch.cuda.is_available(), 'Enable GPU in Kaggle'"])

            common = [sys.executable, "-u", str(WORK / "rankup_paper_tabpfn.py"),
                      "--upstream", str(SOURCE), "--raw", RAW_DIR, "--dataset", *DATASETS,
                      "--method", "rankup_distill", "--latent-op", OPERATOR,
                      "--distill-weight", str(DISTILL_WEIGHT), "--percent", str(PERCENT),
                      "--chunk", str(QUERY_CHUNK), "--context", str(TRAIN_CONTEXT),
                      "--parallel-gpus", str(PARALLEL_GPUS)]
            search_command = [*common, "--out", str(SEARCH_OUT), "--noise-grid", "--seed", "42",
                              "--steps", str(SEARCH_STEPS)]
            run_logged(search_command)

            grid_results = SEARCH_OUT / "validation_grid.csv"
            if not grid_results.is_file():
                raise FileNotFoundError(f"Grid validation tidak ditemukan: {grid_results}")
            final_command = [*common, "--out", str(FINAL_OUT), "--grid-results", str(grid_results),
                             "--seed", *FINAL_SEEDS, "--steps", str(FINAL_STEPS)]
            if SAVE_CHECKPOINTS:
                final_command += ["--save-checkpoints"]
            run_logged(final_command)
        finally:
            shutil.make_archive(str(archive.with_suffix("")), "zip", root_dir=OUT)
            print(f"ZIP gabungan search + final (termasuk hasil parsial bila gagal): {archive}", flush=True)
        """).strip().splitlines(keepends=True)
        book["cells"][-1]["source"] = runner
        path = all_in_one / f"kaggle_rankup_distill_{operator}_all_label{percent:02}.ipynb"
        path.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n")

guide = all_in_one / "README.md"
guide.write_text(dedent("""
# RankUp-distill 10% dan 30% · satu kali run per notebook

Setiap notebook menjalankan **search weak/strong lalu training akhir tiga seed
secara otomatis**. Tidak perlu mengganti mode atau memasang CSV grid secara
manual. Satu notebook menangani satu operator dan empat dataset.

## Pembagian akun

| Gelombang | Akun 1 | Akun 2 | Akun 3 | Akun 4 |
|---|---|---|---|---|
| 1 | Gaussian | Zero-out | SCARF | TabCutMix |
| 2 | Dropout | Angular | TabCutMix Plus | Range-limited |

Jalankan semua notebook label 10% terlebih dahulu, lalu yang label 30%. Tiap
notebook mencari 20 pasangan per dataset pada seed 42 dan 512 langkah, kemudian
melatih pasangan terpilih dengan seed 42, 123, 456 dan 3.072 langkah.

Tambahkan dataset Kaggle dari
[`tahap9_kaggle_4_dataset.zip`](../rankup_distill/tahap9_kaggle_4_dataset.zip)
sebagai input dan aktifkan GPU T4 x2 serta Internet. Setiap notebook menghasilkan
satu ZIP gabungan di `/kaggle/working` yang berisi grid validation dan hasil
training akhir.
""").strip() + "\n")

all_in_one_zip = HERE.parent / "notebook" / "rankup_distill_10_30.zip"
with ZipFile(all_in_one_zip, "w", compression=ZIP_DEFLATED) as archive:
    for path in sorted(all_in_one.iterdir()):
        archive.write(path, path.relative_to(all_in_one.parent))
