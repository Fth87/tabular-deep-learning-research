# Barchart semua hasil eksperimen tahap 8 yang belum di-commit

Ditemukan **3327 skor validasi** dari **10 kelompok eksperimen** dan **26 grafik**. Grafik merangkum seluruh metode yang punya skor tersimpan.

## Cara membaca

- Semua batang memakai **validasi**, bukan test. Jika tersedia `validation_audit`, nilai audit yang dipakai.
- Batang menunjukkan rerata; garis menunjukkan ±1 simpangan baku antar-seed atau antar-mask. Jumlah `n` per metode ada di CSV.
- NHANES memakai QWK terkalibrasi, Pen Digits memakai Macro-F1, dan Superconductivity memakai MSE.
- Grafik dipisahkan menurut kelompok eksperimen dan dataset; hasil dengan protokol atau jumlah replikasi berbeda tidak dicampur.
- Hanya folder hasil eksperimen yang saat ini berstatus untracked di Git yang dimasukkan. Hasil konteks yang sudah tracked tidak dicampur.
- Eksperimen Modal SSR-RCUS yang dibatalkan tidak punya hasil akhir lokal, jadi tidak muncul sebagai skor.

## Semua grafik

[Buka PDF lengkap (26 halaman)](barchart_semua_hasil_validasi.pdf) · [Data skor per-run](data_validasi_semua_experiment.csv) · [Rerata dan SD](ringkasan_semua_hasil_validasi.csv)

### Benchmark SSL graph · nhanes

![Benchmark SSL graph · nhanes](visualisasi_semua_hasil_belum_commit/benchmark_ssl_graph_nhanes.png)

### Benchmark SSL graph · pendigits

![Benchmark SSL graph · pendigits](visualisasi_semua_hasil_belum_commit/benchmark_ssl_graph_pendigits.png)

### Benchmark SSL graph · superconductivity

![Benchmark SSL graph · superconductivity](visualisasi_semua_hasil_belum_commit/benchmark_ssl_graph_superconductivity.png)

### Fine-tuning TabPFN · nhanes

![Fine-tuning TabPFN · nhanes](visualisasi_semua_hasil_belum_commit/fine-tuning_tabpfn_nhanes.png)

### Fine-tuning TabPFN · pendigits

![Fine-tuning TabPFN · pendigits](visualisasi_semua_hasil_belum_commit/fine-tuning_tabpfn_pendigits.png)

### Fine-tuning TabPFN · superconductivity

![Fine-tuning TabPFN · superconductivity](visualisasi_semua_hasil_belum_commit/fine-tuning_tabpfn_superconductivity.png)

### Graph multi-view awal · Pen Digits · pendigits

![Graph multi-view awal · Pen Digits · pendigits](visualisasi_semua_hasil_belum_commit/graph_multi-view_awal_pen_digits_pendigits.png)

### Graph multi-view lengkap · nhanes

![Graph multi-view lengkap · nhanes](visualisasi_semua_hasil_belum_commit/graph_multi-view_lengkap_nhanes.png)

### Graph multi-view lengkap · pendigits

![Graph multi-view lengkap · pendigits](visualisasi_semua_hasil_belum_commit/graph_multi-view_lengkap_pendigits.png)

### Graph multi-view lengkap · superconductivity

![Graph multi-view lengkap · superconductivity](visualisasi_semua_hasil_belum_commit/graph_multi-view_lengkap_superconductivity.png)

### SSR-RCUS · fine-tune · nhanes

![SSR-RCUS · fine-tune · nhanes](visualisasi_semua_hasil_belum_commit/ssr-rcus_fine-tune_nhanes.png)

### SSR-RCUS · fine-tune · pendigits

![SSR-RCUS · fine-tune · pendigits](visualisasi_semua_hasil_belum_commit/ssr-rcus_fine-tune_pendigits.png)

### SSR-RCUS · fine-tune · superconductivity

![SSR-RCUS · fine-tune · superconductivity](visualisasi_semua_hasil_belum_commit/ssr-rcus_fine-tune_superconductivity.png)

### SSR-RCUS · variasi head · nhanes

![SSR-RCUS · variasi head · nhanes](visualisasi_semua_hasil_belum_commit/ssr-rcus_variasi_head_nhanes.png)

### SSR-RCUS · variasi head · pendigits

![SSR-RCUS · variasi head · pendigits](visualisasi_semua_hasil_belum_commit/ssr-rcus_variasi_head_pendigits.png)

### SSR-RCUS · variasi head · superconductivity

![SSR-RCUS · variasi head · superconductivity](visualisasi_semua_hasil_belum_commit/ssr-rcus_variasi_head_superconductivity.png)

### TabPFN RankUp dan distilasi · nhanes

![TabPFN RankUp dan distilasi · nhanes](visualisasi_semua_hasil_belum_commit/tabpfn_rankup_dan_distilasi_nhanes.png)

### TabPFN RankUp dan distilasi · pendigits

![TabPFN RankUp dan distilasi · pendigits](visualisasi_semua_hasil_belum_commit/tabpfn_rankup_dan_distilasi_pendigits.png)

### TabPFN RankUp dan distilasi · superconductivity

![TabPFN RankUp dan distilasi · superconductivity](visualisasi_semua_hasil_belum_commit/tabpfn_rankup_dan_distilasi_superconductivity.png)

### TabPFN adapter SSL · nhanes

![TabPFN adapter SSL · nhanes](visualisasi_semua_hasil_belum_commit/tabpfn_adapter_ssl_nhanes.png)

### TabPFN adapter SSL · pendigits

![TabPFN adapter SSL · pendigits](visualisasi_semua_hasil_belum_commit/tabpfn_adapter_ssl_pendigits.png)

### TabPFN adapter SSL · superconductivity

![TabPFN adapter SSL · superconductivity](visualisasi_semua_hasil_belum_commit/tabpfn_adapter_ssl_superconductivity.png)

### TabPFN self-training loop · CF-MIC · nhanes

![TabPFN self-training loop · CF-MIC · nhanes](visualisasi_semua_hasil_belum_commit/tabpfn_self-training_loop_cf-mic_nhanes.png)

### TabPFN self-training loop · CF-MIC · pendigits

![TabPFN self-training loop · CF-MIC · pendigits](visualisasi_semua_hasil_belum_commit/tabpfn_self-training_loop_cf-mic_pendigits.png)

### TabPFN self-training loop · CF-MIC · superconductivity

![TabPFN self-training loop · CF-MIC · superconductivity](visualisasi_semua_hasil_belum_commit/tabpfn_self-training_loop_cf-mic_superconductivity.png)

### Weighted Kumo pilot · Pen Digits · pendigits

![Weighted Kumo pilot · Pen Digits · pendigits](visualisasi_semua_hasil_belum_commit/weighted_kumo_pilot_pen_digits_pendigits.png)
