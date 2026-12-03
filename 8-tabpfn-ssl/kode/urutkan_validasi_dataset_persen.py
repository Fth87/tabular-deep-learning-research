"""Rank experiment summaries separately by dataset and labeled-data fraction."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from sklearn.metrics import cohen_kappa_score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
SOURCE = OUT / "ringkasan_semua_hasil_validasi.csv"
RANKED_CSV = OUT / "peringkat_validasi_per_dataset_persen.csv"
REPORT_MD = OUT / "perbandingan_validasi_per_dataset_persen.md"
PDF = OUT / "barchart_perbandingan_dataset_persen.pdf"
CHART_DIR = OUT / "barchart_per_dataset_persen"

TASK_ORDER = ("nhanes", "pendigits", "superconductivity")
PERCENT_ORDER = ("1", "10", "30")
METRIC_LABELS = {
    "nhanes": ("QWK terkalibrasi", "lebih tinggi lebih baik", "higher"),
    "pendigits": ("Macro-F1", "lebih tinggi lebih baik", "higher"),
    "superconductivity": ("MSE", "lebih rendah lebih baik", "lower"),
}
METRIC_KEYS = {"nhanes": "qwk_calibrated", "pendigits": "macro_f1", "superconductivity": "mse"}
STAGE7 = ROOT.parent / "7-tabpfn-latent" / "versi 3.5" / "kaggle_data"
DATA = ROOT.parent / "5-augmentasi-latent" / "data"


def load_summary():
    with SOURCE.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def rank_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        family = row.get("family", "").casefold()
        if "graph" in family or "graf" in family:
            continue
        if row["dataset"] in TASK_ORDER and row["percent"] in PERCENT_ORDER:
            groups[(row["dataset"], row["percent"])].append(row)

    ranked = []
    for (dataset, percent), items in groups.items():
        direction = METRIC_LABELS[dataset][2]
        items.sort(key=lambda r: float(r["mean_validation"]), reverse=(direction == "higher"))
        last_value, last_rank = None, 0
        for index, row in enumerate(items, 1):
            value = float(row["mean_validation"])
            if last_value is None or not math.isclose(value, last_value, rel_tol=0.0, abs_tol=1e-12):
                last_rank = index
                last_value = value
            ranked.append({**row, "rank": last_rank})
    return sorted(ranked, key=lambda r: (TASK_ORDER.index(r["dataset"]),
                                         PERCENT_ORDER.index(r["percent"]), r["rank"], r["family"], r["method"]))


def stage7_tabpfn_baseline():
    """Summarize the ordinary TabPFN 3.5 row from Stage 7 for each seed."""
    result_files = sorted((STAGE7 / "hasil").glob("results_gpu*.jsonl"))
    runs = [json.loads(line) for path in result_files
            for line in path.read_text().splitlines() if line.strip()]
    runs = [row for row in runs if row.get("name") == "tabpfn"]
    if len(runs) != 27:
        raise ValueError(f"Hasil TabPFN tahap 7 harus 27 run, ditemukan {len(runs)}.")

    grouped = defaultdict(list)
    for row in runs:
        dataset = row["dataset"]
        percent = str(row["label_percent"])
        if dataset == "nhanes":
            folder = DATA / f"label_{int(percent):02d}" / dataset
            with np.load(folder / "validation.npz") as split:
                target = split["y"]
            levels = np.asarray(json.loads((folder / "manifest.json").read_text())["target_values"])
            cache_path = STAGE7 / "cache" / f"{dataset}_{int(percent):02d}_s{row['seed']}.npz"
            with np.load(cache_path) as cache:
                prediction = np.asarray(cache["t_val"]).reshape(-1)
            if len(target) != len(prediction):
                raise ValueError(f"Panjang target/prediksi validasi tidak cocok: {cache_path}")
            cutoffs = np.quantile(prediction,
                                  np.cumsum([(target == level).mean() for level in levels])[:-1])
            predicted_class = levels[np.searchsorted(cutoffs, prediction, side="right")]
            raw_prediction = levels[np.abs(prediction[:, None] - levels).argmin(axis=1)]
            raw_qwk = cohen_kappa_score(target, raw_prediction, labels=levels, weights="quadratic")
            if not np.isclose(raw_qwk, row["validation"]["qwk"], atol=1e-8, rtol=0):
                raise ValueError(f"QWK cache tidak cocok dengan JSONL: {cache_path}")
            score = cohen_kappa_score(target, predicted_class, labels=levels, weights="quadratic")
        else:
            metric = METRIC_KEYS[dataset]
            score = float(row["validation"][metric])
        grouped[(dataset, percent)].append((row["seed"], float(score)))

    rows = []
    source = "7-tabpfn-latent/versi 3.5/kaggle_data/hasil/results_gpu*.jsonl"
    for (dataset, percent), values in grouped.items():
        scores = [score for _, score in values]
        metric_label, direction_text, direction = METRIC_LABELS[dataset]
        rows.append({
            "dataset": dataset,
            "percent": percent,
            "family": "TabPFN 3.5 langsung · tahap 7",
            "method": "tabpfn",
            "metric": METRIC_KEYS[dataset],
            "metric_label": metric_label,
            "direction": direction,
            "mean_validation": statistics.mean(scores),
            "sd_validation": statistics.stdev(scores) if len(scores) > 1 else "",
            "n": len(scores),
            "replicates": ";".join(str(seed) for seed, _ in values),
            "source": source,
        })
    return rows


def write_ranked_csv(rows):
    columns = ["dataset", "percent", "rank", "family", "method", "metric",
               "mean_validation", "sd_validation", "n", "replicates", "source"]
    with RANKED_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in columns} for row in rows)


def plot_group(dataset, percent, rows):
    metric, direction_text, direction = METRIC_LABELS[dataset]
    is_higher = direction == "higher"
    height = max(7.5, 0.28 * len(rows) + 2.4)
    fig, ax = plt.subplots(figsize=(18, height))
    labels = [f"{row['family']} · {row['method']}" for row in rows]
    means = [float(row["mean_validation"]) for row in rows]
    errors = [float(row["sd_validation"]) if row.get("sd_validation") else 0.0 for row in rows]
    direct_tabpfn = "TabPFN 3.5 langsung · tahap 7"
    colors = ["#E76F51" if row["family"] == direct_tabpfn else "#287A78" for row in rows]
    bars = ax.barh(range(len(rows)), means, xerr=errors, capsize=2.2,
                   color=colors, height=0.76, edgecolor="white", linewidth=0.35)
    ax.bar_label(bars, labels=[f"{value:.3f}" for value in means], padding=3, fontsize=7)
    ax.set_yticks(range(len(rows)), labels, fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlabel(f"Validasi · {metric} ({direction_text})", fontsize=10)
    ax.set_title(f"{dataset.title()} · {percent}% label\nSemua kelompok eksperimen", loc="left",
                 fontsize=15, fontweight="bold", pad=14)
    ax.grid(axis="x", color="#d8dde3", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    if dataset in ("nhanes", "pendigits"):
        ax.set_xlim(0, 1.06)
    else:
        xmax = max((m + e for m, e in zip(means, errors, strict=True)), default=1)
        ax.set_xlim(0, xmax * 1.12)
    fig.subplots_adjust(left=0.41, right=0.97, top=0.95, bottom=0.055)
    return fig


def plot_top5_dataset(dataset, groups):
    fig, axes = plt.subplots(3, 1, figsize=(18, 12))
    fig.suptitle(f"Top 5 metode · {dataset.title()}", x=0.04, ha="left",
                 fontsize=19, fontweight="bold")
    fig.text(0.04, 0.925,
             "Satu panel per persentase label. Jingga hanya menandai TabPFN 3.5 langsung · tahap 7.",
             fontsize=10, color="#475569")
    direct_tabpfn = "TabPFN 3.5 langsung · tahap 7"
    metric, direction_text, _ = METRIC_LABELS[dataset]
    for ax, percent in zip(axes, PERCENT_ORDER, strict=True):
        top = list(reversed(groups.get((dataset, percent), [])[:5]))
        means = [float(item["mean_validation"]) for item in top]
        errors = [float(item["sd_validation"]) if item.get("sd_validation") else 0.0
                  for item in top]
        labels = [f"{item['rank']}. {item['family']} / {item['method']}" for item in top]
        colors = ["#E76F51" if item["family"] == direct_tabpfn else "#287A78"
                  for item in top]
        bars = ax.barh(range(len(top)), means, xerr=errors, capsize=2,
                       color=colors, height=0.68, edgecolor="white", linewidth=0.35)
        ax.bar_label(bars, labels=[f"{value:.3f}" for value in means],
                     padding=3, fontsize=8)
        ax.set_yticks(range(len(top)), labels, fontsize=8.5)
        ax.set_title(f"{percent}% label", loc="left", fontsize=11,
                     fontweight="bold", pad=6)
        ax.grid(axis="x", color="#d8dde3", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.set_xlabel(f"{metric} · {direction_text}", fontsize=9)
        if dataset in ("nhanes", "pendigits"):
            ax.set_xlim(0, 1.08)
        else:
            xmax = max((m + e for m, e in zip(means, errors, strict=True)), default=1)
            ax.set_xlim(0, xmax * 1.16)

    fig.subplots_adjust(left=0.43, right=0.98, top=0.88, bottom=0.06, hspace=0.50)
    return fig


def fmt(value):
    return f"{float(value):.4f}" if value not in (None, "") else "—"


def main():
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    for old in CHART_DIR.glob("*.png"):
        old.unlink()
    ranked = rank_rows([*load_summary(), *stage7_tabpfn_baseline()])
    write_ranked_csv(ranked)

    groups = defaultdict(list)
    for row in ranked:
        groups[(row["dataset"], row["percent"])].append(row)

    markdown = [
        "# Perbandingan validasi per dataset dan persentase label",
        "",
        f"**{len(ranked)} baris metode** diurutkan terpisah dalam setiap dataset dan fraksi label. "
        "Termasuk baseline TabPFN 3.5 langsung dari tahap 7.",
        "",
        "Eksperimen berbasis graf tidak disertakan.",
        "",
        "NHANES diurutkan berdasarkan QWK terkalibrasi (tinggi lebih baik), Pen Digits berdasarkan Macro-F1 (tinggi lebih baik), dan Superconductivity berdasarkan MSE (rendah lebih baik). Bar jingga hanya menandai baseline TabPFN 3.5 langsung dari tahap 7.",
        "",
        "QWK validasi NHANES tahap 7 dihitung ulang dengan batas kelas dari distribusi label validation, memakai prediksi cache validation tahap 7; test tidak digunakan untuk kalibrasi.",
        "",
        "Peringkat ini bersifat deskriptif. Tiap eksperimen dapat memakai jumlah seed/mask dan prosedur validasi yang berbeda; lihat kolom `n`, `replicates`, dan `family` pada CSV sebelum menyimpulkan keunggulan statistik.",
        "",
        f"[CSV lengkap dengan seluruh peringkat]({RANKED_CSV.name}) · [PDF semua grafik]({PDF.name})",
        "",
    ]
    with PdfPages(PDF) as pdf:
        for dataset in TASK_ORDER:
            metric = METRIC_LABELS[dataset][0]
            for percent in PERCENT_ORDER:
                rows = groups.get((dataset, percent), [])
                if not rows:
                    continue
                png = CHART_DIR / f"{dataset}_{percent}pct.png"
                fig = plot_group(dataset, percent, rows)
                fig.savefig(png, dpi=150, bbox_inches="tight", facecolor="white")
                pdf.savefig(fig, bbox_inches="tight", facecolor="white")
                plt.close(fig)

                markdown.extend([
                    f"## {dataset.title()} · {percent}% label · {metric}",
                    "",
                    f"![Peringkat {dataset} {percent}%]({png.relative_to(OUT).as_posix()})",
                    "",
                    "| Rank | Kelompok eksperimen | Metode | Validasi ± SD | n |",
                    "|---:|---|---|---:|---:|",
                ])
                for row in rows[:10]:
                    sd = fmt(row["sd_validation"])
                    spread = f"{fmt(row['mean_validation'])} ± {sd}" if sd != "—" else fmt(row["mean_validation"])
                    markdown.append(f"| {row['rank']} | {row['family']} | `{row['method']}` | {spread} | {row['n']} |")
                markdown.append("")

        for dataset in TASK_ORDER:
            top5_png = CHART_DIR / f"top5_{dataset}.png"
            fig = plot_top5_dataset(dataset, groups)
            fig.savefig(top5_png, dpi=170, bbox_inches="tight", facecolor="white")
            pdf.savefig(fig, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            markdown.extend([
                f"## Top 5 · {dataset.title()}",
                "",
                f"![Top 5 {dataset}]({top5_png.relative_to(OUT).as_posix()})",
                "",
            ])

    REPORT_MD.write_text("\n".join(markdown), encoding="utf-8")
    print(f"Peringkat: {len(ranked)}; kelompok dataset-persen: {len(groups)}")
    print(RANKED_CSV)
    print(REPORT_MD)
    print(PDF)


if __name__ == "__main__":
    main()
