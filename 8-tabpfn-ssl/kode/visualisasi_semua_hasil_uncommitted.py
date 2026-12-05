"""Build validation bar charts for every available Stage 8 experiment result."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
CHART_DIR = OUTPUT / "visualisasi_semua_hasil_belum_commit"
PDF_PATH = OUTPUT / "barchart_semua_hasil_validasi.pdf"
CSV_PATH = OUTPUT / "ringkasan_semua_hasil_validasi.csv"
RAW_PATH = OUTPUT / "data_validasi_semua_experiment.csv"
REPORT_PATH = OUTPUT / "visualisasi_semua_hasil_belum_commit.md"

TASKS = {
    "nhanes": ("qwk_calibrated", "QWK terkalibrasi ↑", "higher"),
    "pendigits": ("macro_f1", "Macro-F1 ↑", "higher"),
    "superconductivity": ("mse", "MSE ↓", "lower"),
}
PERCENT_COLORS = {"1": "#33658A", "10": "#2A9D8F", "30": "#E09F3E"}
PERCENT_ORDER = ("1", "10", "30")


def read_json(path: Path):
    return json.loads(path.read_text())


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def add(rows, *, family, dataset, percent, method, value, replicate, source):
    if dataset not in TASKS or value in (None, ""):
        return
    try:
        score = float(value)
    except (TypeError, ValueError):
        return
    if not math.isfinite(score):
        return
    metric, metric_label, direction = TASKS[dataset]
    rows.append({
        "family": family,
        "dataset": dataset,
        "percent": str(percent),
        "method": str(method),
        "metric": metric,
        "metric_label": metric_label,
        "direction": direction,
        "validation": score,
        "replicate": str(replicate),
        "source": str(source.relative_to(OUTPUT)),
    })


def add_flat_result_file(rows, path, family, dataset_override=None):
    if not path.is_file():
        return
    for item in read_json(path):
        dataset = dataset_override or item.get("dataset")
        metric = TASKS.get(dataset, (None,))[0]
        scores = item.get("validation", {})
        value = scores.get(metric) if isinstance(scores, dict) else None
        # Graph-style benchmark files expose an independent audit fold.
        if value is None:
            value = item.get("validation_audit")
        add(
            rows,
            family=family,
            dataset=dataset,
            percent=item.get("percent", item.get("label_percent", 1)),
            method=item.get("method", item.get("name", "unknown")),
            value=value,
            replicate=item.get("seed", item.get("mask", "")),
            source=path,
        )


def collect():
    rows = []

    for folder, family in (
        ("hasil_graph_multiview_complete_full_371289c72c", "Graph multi-view lengkap"),
        ("hasil_ssl_benchmark_full_80d57ba451", "Benchmark SSL graph"),
    ):
        path = OUTPUT / folder / "results.json"
        if path.is_file():
            for item in read_json(path):
                add(rows, family=family, dataset=item.get("dataset"),
                    percent=item.get("percent", 1), method=item.get("method", "unknown"),
                    value=item.get("validation_audit"), replicate=item.get("mask", ""),
                    source=path)

    # Earlier graph exploration was Pen Digits only; keep it separate from the
    # completed three-dataset experiment.
    path = OUTPUT / "hasil_graph_multiview_full_9990e6a16b" / "results.json"
    add_flat_result_file(rows, path, "Graph multi-view awal · Pen Digits", "pendigits")

    for folder, family in (
        ("hasil_tabpfn_adapter_ssl_full_6c9b806921", "TabPFN adapter SSL"),
        ("hasil_tabpfn_finetune_full_34693fdde8", "Fine-tuning TabPFN"),
    ):
        path = OUTPUT / folder / "results.json"
        if not path.is_file():
            continue
        for item in read_json(path):
            dataset = item.get("dataset")
            metric = TASKS.get(dataset, (None,))[0]
            score = item.get("validation", {}).get(metric)
            add(rows, family=family, dataset=dataset, percent=item.get("percent", 1),
                method=item.get("method", "unknown"), value=score,
                replicate=item.get("seed", ""), source=path)

    path = OUTPUT / "hasil_tabpfn_loop_full_32d35287e3"
    for jsonl in sorted(path.glob("results_gpu*.jsonl")):
        for line in jsonl.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            dataset = item.get("dataset")
            metric = TASKS.get(dataset, (None,))[0]
            add(rows, family="TabPFN self-training loop · CF-MIC", dataset=dataset,
                percent=item.get("label_percent", 1), method=item.get("name", "unknown"),
                value=item.get("validation", {}).get(metric), replicate=item.get("seed", ""),
                source=jsonl)

    path = OUTPUT / "hasil_tabpfn_rankup_all_full_ace27a3df9" / "skor_per_run.csv"
    for item in read_csv(path) if path.is_file() else []:
        dataset = item.get("dataset")
        metric = TASKS.get(dataset, (None,))[0]
        add(rows, family="TabPFN RankUp dan distilasi", dataset=dataset,
            percent=item.get("label_percent", 1), method=item.get("name", "unknown"),
            value=item.get(f"validation_{metric}"), replicate=item.get("seed", ""),
            source=path)

    for folder, family in (
        ("hasil_tabpfn_ssr_rcus_finetune_full_60bc941bed", "SSR-RCUS · fine-tune"),
        ("hasil_tabpfn_ssr_rcus_heads_full_4c1fb7422b", "SSR-RCUS · variasi head"),
    ):
        path = OUTPUT / folder / "scores.csv"
        for item in read_csv(path) if path.is_file() else []:
            add(rows, family=family, dataset=item.get("dataset"),
                percent=item.get("percent", 1), method=item.get("method", "unknown"),
                value=item.get("validation_audit"), replicate=item.get("mask", ""),
                source=path)

    path = OUTPUT / "hasil_weighted_kumo_pilot_7bf913a557" / "results.json"
    if path.is_file():
        for item in read_json(path):
            add(rows, family="Weighted Kumo pilot · Pen Digits", dataset="pendigits",
                percent=1, method=item.get("method", "unknown"),
                value=item.get("validation", {}).get("macro_f1"),
                replicate=item.get("seed", ""), source=path)

    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["family"], row["dataset"], row["percent"], row["method"])
        groups[key].append(row)
    output = []
    for (family, dataset, percent, method), items in groups.items():
        vals = [item["validation"] for item in items]
        output.append({
            "family": family,
            "dataset": dataset,
            "percent": percent,
            "method": method,
            "metric": items[0]["metric"],
            "metric_label": items[0]["metric_label"],
            "direction": items[0]["direction"],
            "mean_validation": mean(vals),
            "sd_validation": stdev(vals) if len(vals) > 1 else "",
            "n": len(vals),
            "replicates": ";".join(item["replicate"] for item in items),
            "source": ";".join(sorted({item["source"] for item in items})),
        })
    return output


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def chart_one(family, dataset, summary):
    task_metric, metric_label, direction = TASKS[dataset]
    subset = [row for row in summary if row["family"] == family and row["dataset"] == dataset]
    methods = sorted({row["method"] for row in subset})
    pct_values = [pct for pct in PERCENT_ORDER if any(row["percent"] == pct for row in subset)]
    if not methods or not pct_values:
        return None

    means = {(row["method"], row["percent"]): row["mean_validation"] for row in subset}
    deviations = {(row["method"], row["percent"]): row["sd_validation"] for row in subset}
    # Keep the baseline visible first; order remaining methods by the 1% score
    # where present, otherwise by their best available validation score.
    def order_key(method):
        if method == "tabpfn":
            return (0, 0.0)
        available = [means[(method, pct)] for pct in pct_values if (method, pct) in means]
        key_score = means.get((method, "1"), (min(available) if direction == "lower" else max(available)))
        return (1, key_score if direction == "higher" else -key_score)
    methods.sort(key=order_key)

    height = max(5.5, 0.40 * len(methods) + 2.0)
    fig, ax = plt.subplots(figsize=(15, height), layout="constrained")
    y = list(range(len(methods)))
    group_height = min(0.75, 0.78 / len(pct_values))
    offsets = [0.0] if len(pct_values) == 1 else [
        (i - (len(pct_values) - 1) / 2) * group_height for i in range(len(pct_values))
    ]
    for pct, offset in zip(pct_values, offsets, strict=True):
        ys, xs, errs, labels = [], [], [], []
        for method, base_y in zip(methods, y, strict=True):
            key = (method, pct)
            if key not in means:
                continue
            ys.append(base_y + offset)
            xs.append(means[key])
            sd = deviations[key]
            errs.append(float(sd) if sd != "" else 0.0)
            labels.append(f"{means[key]:.3f}")
        bars = ax.barh(ys, xs, height=group_height * 0.86,
                       xerr=errs if len(pct_values) > 1 else None,
                       capsize=2.5, color=PERCENT_COLORS[pct], label=f"{pct}% label",
                       alpha=0.94, edgecolor="white", linewidth=0.5)
        ax.bar_label(bars, labels=labels, padding=3, fontsize=7, color="#25303b")

    ax.set_yticks(y, [method.replace("_", " ") for method in methods], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(metric_label, fontsize=10)
    ax.set_title(f"{family}\n{dataset.title()} · validasi · {metric_label}",
                 loc="left", fontsize=15, fontweight="bold", pad=14)
    ax.grid(axis="x", color="#d8dde3", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", colors="#536170")
    ax.legend(title="Fraksi label", frameon=False, ncol=len(pct_values),
              loc="lower right", bbox_to_anchor=(1, 1.01), borderaxespad=0)
    ns = sorted({int(row["n"]) for row in subset})
    n_note = ", ".join(str(n) for n in ns)
    unit = "seed" if "seed" in " ".join(row["source"] for row in subset) else "seed/mask"
    fig.text(0.01, -0.005,
             f"Batang = rerata validasi; garis = ±1 SD; n per metode tercantum di CSV. "
             f"Jumlah replikasi pada panel ini: {n_note}. Metode dibandingkan dalam keluarga eksperimen yang sama.",
             fontsize=8, color="#536170")
    return fig


def main():
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    for previous_chart in CHART_DIR.glob("*.png"):
        previous_chart.unlink()
    rows = collect()
    summary = summarize(rows)
    if not rows:
        raise RuntimeError("Tidak ditemukan skor validasi di hasil Stage 8.")

    raw_columns = ["family", "dataset", "percent", "method", "metric", "metric_label",
                   "direction", "validation", "replicate", "source"]
    summary_columns = ["family", "dataset", "percent", "method", "metric", "metric_label",
                       "direction", "mean_validation", "sd_validation", "n", "replicates", "source"]
    write_csv(RAW_PATH, rows, raw_columns)
    write_csv(CSV_PATH, summary, summary_columns)

    families = sorted({row["family"] for row in summary})
    pdf_pages = []
    chart_links = []
    with PdfPages(PDF_PATH) as pdf:
        for family in families:
            datasets = [name for name in TASKS if any(
                row["family"] == family and row["dataset"] == name for row in summary
            )]
            for dataset in datasets:
                fig = chart_one(family, dataset, summary)
                if fig is None:
                    continue
                slug = "_".join(part.lower() for part in family.replace("·", " ").split())
                image_path = CHART_DIR / f"{slug}_{dataset}.png"
                fig.savefig(image_path, dpi=170, bbox_inches="tight", facecolor="white")
                pdf.savefig(fig, bbox_inches="tight", facecolor="white")
                plt.close(fig)
                chart_links.append((family, dataset, image_path.relative_to(OUTPUT)))

    lines = [
        "# Barchart semua hasil eksperimen tahap 8 yang belum di-commit",
        "",
        f"Ditemukan **{len(rows)} skor validasi** dari **{len(families)} kelompok eksperimen** "
        f"dan **{len(chart_links)} grafik**. Grafik merangkum seluruh metode yang punya skor tersimpan.",
        "",
        "## Cara membaca",
        "",
        "- Semua batang memakai **validasi**, bukan test. Jika tersedia `validation_audit`, nilai audit yang dipakai.",
        "- Batang menunjukkan rerata; garis menunjukkan ±1 simpangan baku antar-seed atau antar-mask. Jumlah `n` per metode ada di CSV.",
        "- NHANES memakai QWK terkalibrasi, Pen Digits memakai Macro-F1, dan Superconductivity memakai MSE.",
        "- Grafik dipisahkan menurut kelompok eksperimen dan dataset; hasil dengan protokol atau jumlah replikasi berbeda tidak dicampur.",
        "- Hanya folder hasil eksperimen yang saat ini berstatus untracked di Git yang dimasukkan. Hasil konteks yang sudah tracked tidak dicampur.",
        "- Eksperimen Modal SSR-RCUS yang dibatalkan tidak punya hasil akhir lokal, jadi tidak muncul sebagai skor.",
        "",
        "## Semua grafik",
        "",
        f"[Buka PDF lengkap ({len(chart_links)} halaman)]({PDF_PATH.name}) · "
        f"[Data skor per-run]({RAW_PATH.name}) · [Rerata dan SD]({CSV_PATH.name})",
        "",
    ]
    for family, dataset, path in chart_links:
        lines.extend([f"### {family} · {dataset}", "", f"![{family} · {dataset}]({path.as_posix()})", ""])
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Skor: {len(rows)}; metode-ringkasan: {len(summary)}; keluarga: {len(families)}; grafik: {len(chart_links)}")
    print(PDF_PATH)
    print(REPORT_PATH)
    print(RAW_PATH)
    print(CSV_PATH)


if __name__ == "__main__":
    main()
