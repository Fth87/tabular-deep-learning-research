"""Run the three Stage 6 SSR-RCUS tasks on detached Modal T4 workers."""

import json
import subprocess
import sys
from hashlib import file_digest, sha256
from itertools import product
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
CODE = Path("/opt/ssr_rcus_tabpfn")
PAPER = Path("/opt/ssr_rcus_upstream")
DATA = Path("/opt/ssr_rcus_data")
STORE = Path("/artifacts")
COMMIT = "e79e53f7555d188435869d24e700ec7fe45cca33"
WEIGHT = "tabpfn-v3.5-20260909.safetensors"
WEIGHT_HASH = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"
DATASETS = ("nhanes", "pendigits", "superconductivity")
SEEDS = (42, 123, 456)
SOURCES = ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_ssr_rcus_backbone.py")

VOLUME_NAME = "ssr-rcus-tabpfn-stage6"
app = modal.App("ssr-rcus-tabpfn-stage6")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .run_commands(
        f"git init {PAPER}",
        f"git -C {PAPER} fetch --depth 1 https://github.com/changchunli/SSR-RCUS.git {COMMIT}",
        f"git -C {PAPER} checkout --detach {COMMIT}",
    )
    .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("tabpfn==10.2.0")
    .env({"TABPFN_NO_BROWSER": "1", "TABPFN_DISABLE_TELEMETRY": "1", "TABPFN_MODEL_CACHE_SIZE": "0",
          "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1"})
)
if modal.is_local():
    project = HERE.parents[1]
    stage6_source = project / "6-ssr-rcus/tabular_rcus.py"
    for source in SOURCES:
        image = image.add_local_file(HERE / source, str(CODE / source))
    image = image.add_local_file(stage6_source, str(CODE / "tabular_rcus_stage6.py"))
    for dataset in DATASETS:
        image = image.add_local_dir(project / "5-augmentasi-latent/data/label_01" / dataset,
                                    str(DATA / "label_01" / dataset))


@app.function(image=image, gpu="T4", cpu=2, memory=8192, timeout=43200,
              max_containers=3, scaledown_window=2, volumes={str(STORE): volume})
def train(run_id, dataset, seed, steps):
    import torch

    volume.reload()
    folder = STORE / run_id / f"{dataset}_01_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"{dataset} · seed {seed} · {steps} langkah · {torch.cuda.get_device_name()}", flush=True)
    command = [sys.executable, "-u", str(CODE / SOURCES[-1]), "--repo", str(PAPER),
               "--data", str(DATA), "--dataset", dataset, "--percent", "1", "--seed", str(seed),
               "--steps", str(steps), "--context", "64", "--chunk", "256",
               "--weights", str(STORE / "weights" / WEIGHT), "--out", str(folder)]
    if dataset == "pendigits":
        command.extend(("--stage6-cls", str(CODE / "tabular_rcus_stage6.py")))
    try:
        subprocess.run(command, check=True)
    finally:
        volume.commit()
    result = json.loads((folder / "tabpfn_ssr_rcus.json").read_text())
    return {"dataset": dataset, "seed": seed, "scores": result["scores"]}


@app.function(image=image, cpu=0.125, memory=1024, timeout=86400, volumes={str(STORE): volume})
def launch(run_id):
    from huggingface_hub import hf_hub_download

    local_dir = STORE / "weights"
    path = Path(hf_hub_download("Prior-Labs/tabpfn_3_5", WEIGHT, local_dir=local_dir))
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != WEIGHT_HASH:
            raise ValueError("Checksum checkpoint TabPFN berbeda.")
    volume.commit()

    smoke = [train.spawn(f"{run_id}-smoke", dataset, 42, 2) for dataset in DATASETS]
    for call in smoke:
        result = call.get()
        print(f"Preflight OK: {result['dataset']}", flush=True)

    runs = [(dataset, seed, train.spawn(run_id, dataset, seed, 12000))
            for dataset, seed in product(DATASETS, SEEDS)]
    print(f"{len(runs)} training dikirim · volume {VOLUME_NAME}/{run_id}", flush=True)
    results, failures = [], []
    for dataset, seed, call in runs:
        try:
            results.append(call.get())
        except Exception as error:
            failures.append({"dataset": dataset, "seed": seed, "reason": str(error)})
    volume.reload()
    output = STORE / run_id
    output.mkdir(exist_ok=True)
    (output / "ringkasan.json").write_text(json.dumps({"runs": results, "failures": failures}, indent=2) + "\n")
    volume.commit()
    if failures:
        raise RuntimeError(f"{len(failures)} training gagal; lihat {output}/ringkasan.json")


@app.local_entrypoint()
def main():
    fingerprint = sha256()
    for source in (*SOURCES, Path(__file__).name):
        fingerprint.update((HERE / source).read_bytes())
    fingerprint.update(stage6_source.read_bytes())
    run_id = f"full_{fingerprint.hexdigest()[:10]}"
    call = launch.spawn(run_id)
    print(f"Coordinator: {call.object_id}\nVolume: {VOLUME_NAME}/{run_id}", flush=True)
