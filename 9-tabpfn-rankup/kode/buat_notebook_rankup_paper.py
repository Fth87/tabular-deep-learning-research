"""Generate the standalone Kaggle notebook with embedded project sources."""
import base64
import io
import json
from pathlib import Path
from textwrap import dedent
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

for source in (STAGE8 / "stage8_common.py", STAGE8 / "tabpfn_konteks.py",
               HERE / "rankup_paper_tabpfn.py"):
    cell("code", f"%%writefile /kaggle/working/{source.name}\n{source.read_text()}")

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
output = HERE.parent / "notebook" / "kaggle_tabpfn_rankup_paper_4_dataset.ipynb"
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(output)

baseline_title = """
# Tahap 9 · TabPFN native: RankUp vs RankUp + distilasi

Dua metode memakai backbone dan decoder regresi bawaan TabPFN 3.5.
RankUp menjalankan ARC dan loss resmi dari paper. RankUp + distilasi
menambah MSE antara prediksi numerik strong dan prediksi TabPFN beku
pada baris tanpa label yang sama. Teacher hanya menerima label train
sebagai konteks. Kedua varian memakai embedding ICL internal,
tanpa student MLP eksternal, RDA, dan augmentasi eksplisit.

**Input tunggal:** ekstrak tahap9_kaggle_4_dataset.zip dan pasang foldernya
sebagai dataset Kaggle. Aktifkan GPU dan Internet.

**Full:** 4 dataset × 3 fraksi label × 3 seed × 2 metode = 72 hasil.
**Smoke:** 1% label, seed 42, 200 langkah. Batasi DATASETS untuk smoke satu dataset.
Unduh ZIP hasil dari output notebook.
"""
with_intro = json.loads(json.dumps(notebook))
with_intro["cells"][0]["source"] = dedent(baseline_title).strip().splitlines(keepends=True)
for item in with_intro["cells"]:
    code = "".join(item["source"])
    if code.startswith("import os"):
        code = code.replace('RUN_ID = "v1"', 'RUN_ID = "v1"\nDISTILL_WEIGHT = 1.0')
        code = code.replace('("42",), 1025)', '("42",), 200)')
        code = code.replace("tahap9_rankup_paper_", "tahap9_rankup_base_distill_")
    elif code.startswith("import base64"):
        code = code.replace('        "--context", str(TRAIN_CONTEXT),',
                            '        "--context", str(TRAIN_CONTEXT), "--method", "rankup", "rankup_distill",\n'
                            '        "--distill-weight", str(DISTILL_WEIGHT),')
    item["source"] = code.splitlines(keepends=True)

baseline = HERE.parent / "notebook" / "kaggle_tabpfn_rankup_base_vs_distill.ipynb"
baseline.write_text(json.dumps(with_intro, ensure_ascii=False, indent=1) + "\n")
print(baseline)
