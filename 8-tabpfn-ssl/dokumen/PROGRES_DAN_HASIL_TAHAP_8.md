# Tahap 8 · Progres, hasil, dan panduan untuk agen

Pembaruan 5 Desember 2026, WIB. Dokumen ini menjadi titik masuk untuk membaca eksperimen yang sudah dijalankan, menemukan skor asal, dan melanjutkan pekerjaan. Tahap 8 menguji apakah data tanpa label dan augmentasi meningkatkan hasil di atas TabPFN 3.5 langsung. Pertanyaan yang diuji berbeda antar keluarga, mulai dari mengganti konteks TabPFN hingga melatih student, adapter, atau backbone.

## Protokol dan cara membaca hasil

| Dataset | Tugas pada kode | Metrik utama | Arah |
|---|---|---|---|
| NHANES | Ordinal lewat prediktor regresi | QWK terkalibrasi | Lebih tinggi |
| Pen Digits | Klasifikasi 10 digit | Macro-F1 | Lebih tinggi |
| Superconductivity | Regresi | MSE | Lebih rendah |

- Fraksi label utama 1%, 10%, dan 30%. Eksperimen awal umumnya memakai seed 42, 123, dan 456. Run graf lengkap dan SSR-RCUS memakai lima subset label. Ambil jumlah dan identitas pengulangan dari konfigurasi atau kolom `n` dan `replicates`.
- Gunakan validasi untuk memilih checkpoint atau varian. Baca test untuk metode yang sama setelah pemilihan. Untuk mengukur efek metode, bandingkan dengan kontrol **dalam run yang sama** pada seed atau subset yang sama.
- Peringkat lintas run adalah ringkasan deskriptif. Jumlah subset, kalibrasi, prosedur pemilihan, dan protokol konteks dapat berbeda. Peringkat validasi tidak menetapkan pemenang test.
- Untuk NHANES, catat apakah QWK mentah atau terkalibrasi. Baseline tahap 7 pada peringkat gabungan dihitung ulang dari prediksi validasi yang tersimpan, memakai distribusi label validasi. Perbandingan SSR-RCUS historis memiliki prosedur pelaporan tersendiri.
- Peringkat gabungan tanpa graf hanya menyorot baseline **TabPFN 3.5 langsung · tahap 7**. Inventaris lengkap dan bukti graf tersedia melalui indeks hasil.

## Progres run yang sudah ada hasilnya

Tanggal adalah bukti progres dari riwayat proyek atau waktu artefak lokal. Arsip hasil bisa lebih tua daripada revisi terakhir runner atau notebook.

| Progres | Eksperimen dan pertanyaan | Status dan bukti |
|---|---|---|
| 26–27 Nov | **Konteks, distilasi, dan augmentasi awal.** Bandingkan TabPFN langsung, student di atas embedding, augmentasi angular dan operator lain. | Selesai. [Hasil full](../output/hasil_tabpfn_konteks/full/ringkasan.md) · [Metodologi awal](EKSPERIMEN_SSL_TABULAR.md) |
| 29 Nov | **RankUp dan distilasi.** Bandingkan student Linear, MLP, dan TabM, serta lokasi rotasi embedding atau hidden. | Full selesai. [Ringkasan kesembilan kondisi](../output/hasil_tabpfn_rankup_all_full_ace27a3df9/ringkasan.md) · [Skor per seed](../output/hasil_tabpfn_rankup_all_full_ace27a3df9/skor_per_run.csv) · [Delta berpasangan](../output/hasil_tabpfn_rankup_all_full_ace27a3df9/selisih_berpasangan.csv) |
| 29 Nov | **Self-training dan CF-MIC.** Bandingkan argmax, sampling, cross-fitting antar-fold dan ensemble konteks. | Full selesai. [Validasi dan test](../output/hasil_tabpfn_loop_full_32d35287e3/ringkasan.md) · [Copy rate](../output/hasil_tabpfn_loop_full_32d35287e3/copy_rate.csv) |
| 30 Nov | **Adapter sebelum decoder.** Bandingkan referensi lokal, acak, tetangga cosine dan loss konsistensi tanpa label. | Full selesai. [Hasil](../output/hasil_tabpfn_adapter_ssl_full_6c9b806921/ringkasan.md) · [Skor berpasangan](../output/hasil_tabpfn_adapter_ssl_full_6c9b806921/paired_deltas.csv) · [Audit](RISET_SSL_SETELAH_ADAPTER.md) |
| 1 Des | **WeightedPFN + Kumo.** Uji consensus pseudo-label dan bobot context pada Pen Digits 1%. | Pilot selesai. Consensus weighted mencatat Macro-F1 test 0,8700 vs 0,8734 untuk TabPFN langsung. [Hasil](../output/hasil_weighted_kumo_pilot_7bf913a557/ringkasan.md) |
| 1 Des | **Fine-tuning native.** Bandingkan TabPFN langsung, head-only, DiagScale dan full; validasi dapat memilih epoch 0. | Full tiga dataset selesai. [Hasil dan epoch terpilih](../output/hasil_tabpfn_finetune_full_34693fdde8/ringkasan.md) |
| 1 Des | **Benchmark SSL awal.** Uji koreksi residual, propagasi label dan pseudo-label pada split yang sama. | Full selesai. [Hasil per dataset dan fraksi](../output/hasil_ssl_benchmark_full_80d57ba451/ringkasan.md) |
| 2 Des | **Graph multi-view dan clustering.** Mulai dari pilot Pen Digits, lalu tambah tiga dataset, afinitas TabPFN dan audit validasi. | Kedua run selesai. [Pilot](../output/hasil_graph_multiview_full_9990e6a16b/ringkasan.md) · [Benchmark lengkap](../output/hasil_graph_multiview_complete_full_371289c72c/ringkasan.md) |
| 2 Des | **SSR-RCUS dengan beberapa head.** Bandingkan Linear, MLP, FT-Transformer dan TabM di atas embedding TabPFN beku beserta kontrol. | Full selesai. [Skor](../output/hasil_tabpfn_ssr_rcus_heads_full_4c1fb7422b/scores.csv) · [Delta berpasangan](../output/hasil_tabpfn_ssr_rcus_heads_full_4c1fb7422b/paired_deltas.csv) |
| 2–3 Des | **SSR-RCUS fine-tuning.** Uji frozen, dua blok terakhir, full dan kontrol berlabel. | Full selesai. [Ringkasan](../output/hasil_tabpfn_ssr_rcus_finetune_full_60bc941bed/ringkasan.md) · [Skor](../output/hasil_tabpfn_ssr_rcus_finetune_full_60bc941bed/scores.csv) · [Audit paper dan implementasi](RISET_SSR_RCUS_TABPFN_HEAD.md#audit-fine-tuning-end-to-end--3-desember-2026) |
| 3 Des | **Konsolidasi.** Buat inventaris seluruh hasil, peringkat tanpa graf dan Top 5 per dataset, serta diagram RankUp. | Selesai. [Peringkat](../output/perbandingan_validasi_per_dataset_persen.md) · [PDF](../output/barchart_perbandingan_dataset_persen.pdf) · [Diagram](../gambar/arsitektur/) |

### Notebook dengan status hasil terpisah

- **SSR-RCUS dengan penggantian backbone**, **head-only**, dan **regresi** punya entry point Kaggle. Ada juga runner Modal. Indeks ini belum mencatat artefak full untuk notebook tersebut. Run SSR-RCUS heads dan SSR-RCUS fine-tuning di atas adalah eksperimen terpisah.
- **TANDEM**, **perbandingan SEMI2, CC-SSL, CoGameReg**, dan **replikasi CoGameReg** punya notebook. Indeks ini belum mencatat hasil full untuk masing-masing notebook. [Daftar entry point](../README.md)

## Peringkat validasi tanpa graf

Angka berikut berasal dari [CSV peringkat lengkap](../output/peringkat_validasi_per_dataset_persen.csv). Kolom kanan adalah baseline historis tahap 7 untuk orientasi. Untuk klaim peningkatan, baca delta berpasangan dalam run asal.

| Dataset | Label | Varian teratas | Validasi | n | TabPFN langsung tahap 7 |
|---|---:|---|---:|---:|---:|
| NHANES | 1% | `mlp_rankup_distill` | 0,290613 | 3 | 0,264468 |
| NHANES | 10% | `linear_distill` | 0,376018 | 3 | 0,352052 |
| NHANES | 30% | `mlp_rankup_distill_embedding` | 0,409135 | 3 | 0,392576 |
| Pen Digits | 1% | `tabpfn_loop_hard_k1` dan `k2`, seri | 0,920480 | 3 | 0,909241 |
| Pen Digits | 10% | `tabpfn_cfmic_sample_m4` | 0,992493 | 3 | 0,988653 |
| Pen Digits | 30% | `mlp_rankup_distill` dan `mlp_rankup_distill_hidden`, seri | 0,997970 | 3 | 0,997061 |
| Superconductivity | 1% | `blend_selection` dari percobaan SSR-RCUS head | 266,935065 | 5 | 288,065145 |
| Superconductivity | 10% | `adapter_random` | 149,299032 | 3 | 150,031611 |
| Superconductivity | 30% | `mlp_rankup_distill` | 104,820857 | 3 | 105,583199 |

### Temuan yang bisa ditelusuri ke run asal

- **NHANES 1%.** MLP RankUp + distilasi mencapai QWK 0,2906 validasi dan 0,2811 test. TabPFN langsung pada run yang sama mencapai 0,2645 dan 0,2741. [Sumber](../output/hasil_tabpfn_rankup_all_full_ace27a3df9/ringkasan.md)
- **Pen Digits 10%.** CF-MIC memperoleh Macro-F1 0,99249 pada validasi. Pada test, hard self-training mencapai 0,98266 dan unggul pada ketiga seed dibanding CF-MIC yang mencapai 0,97685. TabPFN langsung mencapai sekitar 0,97030. [Sumber](../output/hasil_tabpfn_loop_full_32d35287e3/ringkasan.md)
- **Superconductivity 10%.** `adapter_random` memperoleh MSE 149,2990 validasi dan 162,9089 test. TabPFN langsung dalam run adapter memperoleh 150,0632 dan 163,3744. `adapter_random` memakai data tanpa label sebagai referensi; loss konsistensi tanpa label khusus varian `adapter_ssl`. [Sumber](../output/hasil_tabpfn_adapter_ssl_full_6c9b806921/ringkasan.md)
- **Graph SSL 1% dengan lima subset.** Pen Digits mencapai Macro-F1 test 0,9320 dengan afinitas TabPFN vs 0,8488 pada kontrol langsung. Pada NHANES, kontrol supervised multi-view memperoleh QWK test tertinggi 0,2675, dan K-Means K=10 mencapai 0,2597. Pada Superconductivity, validasi memilih bobot nol untuk kandidat graf dan clustering, sehingga MSE test kembali ke baseline 311,4591. [Sumber](../output/hasil_graph_multiview_complete_full_371289c72c/ringkasan.md)
- **SSR-RCUS fine-tuning 1%.** Baseline TabPFN native mengungguli `full_rcus` secara rerata pada ketiga dataset. Pada pasangan `full_rcus` vs `full_rcus_labeled`, data tanpa label memberi delta rerata test +0,00079 QWK, +0,00002 Macro-F1 dan −10,49 MSE. Perbandingan ini menjawab pertanyaan tentang tambahan data tanpa label pada konfigurasi full. [Sumber](../output/hasil_tabpfn_ssr_rcus_finetune_full_60bc941bed/paired_deltas.csv)

## Kamus varian dan rujukan kode

| Nama | Interpretasi |
|---|---|
| `mlp_rankup_distill` | MLP dilatih dari awal di atas embedding TabPFN beku. Loss supervised, RankUp dan distilasi aktif. Weak dan strong memakai embedding yang sama. Dropout 10% pada MLP membuat dua forward dapat berbeda. |
| `mlp_rankup_distill_embedding` / `_hidden` | Rotasi angular pada jalur strong sebelum MLP / sesudah body MLP dan sebelum head. |
| `linear_distill` / `tabm_distill` | Student Linear / TabM, label asli dan distilasi prediksi TabPFN. Kedua varian memakai RankUp off dan tanpa rotasi angular. |
| `tabpfn_loop_hard_k1` / `k2` | Self-training; masukkan kelas argmax sebagai pseudo-label ke konteks TabPFN selama satu / dua putaran. |
| `tabpfn_cfmic_sample_m4` | Perbarui probabilitas pseudo-label antar-fold dan ambil empat sampel konteks. Prediksi akhir merata-ratakan probabilitas dari empat konteks. |
| `adapter_random` | Adapter residual dilatih dengan label asli dan KL anchor. Referensi acak dari pool train tanpa label dipakai bersama oleh semua query. TabPFN dan decoder asli beku. |

[RankUp dan distilasi](../kode/tabpfn_rankup.py) · [CF-MIC](../kode/tabpfn_loop.py) · [Adapter](../kode/tabpfn_adapter_ssl.py) · [Diagram MLP tanpa rotasi](../gambar/arsitektur/tabpfn_mlp_rankup_distill_en.pdf) · [Diagram varian angular](../gambar/arsitektur/tabpfn_rankup_distillation_en.pdf)

## Cara melanjutkan dari repositori

1. Buka [indeks hasil](../output/README.md). Dari ringkasan yang relevan, catat nama varian, split, fraksi, metrik, seed atau mask, dan kontrol satu run.
2. Cek `config.json`, skor per run dan delta berpasangan. Dokumentasikan perbedaan protokol ketika membandingkan beberapa run. Gunakan QWK, Macro-F1, atau MSE secara terpisah.
3. Untuk menjalankan ulang, pilih entry point di [README tahap 8](../README.md) dan cocokkan input dengan [Panduan Kaggle](PANDUAN_KAGGLE.md). Jalankan training di Kaggle sesuai konfigurasi eksperimen atau lewat runner Modal untuk backbone SSR-RCUS.
4. Untuk visualisasi lokal saja, gunakan `kode/visualisasi_semua_hasil_uncommitted.py` untuk inventaris dan `kode/urutkan_validasi_dataset_persen.py` untuk peringkat tanpa graf. Regenerasi baseline QWK tahap 7 memerlukan cache prediksi validasi lokal. Jika cache tidak tersedia, gunakan CSV dan PDF yang sudah direkam.
5. Simpan konfigurasi, skor, delta dan ringkasan Markdown saat ada run baru. Arsip ZIP, NPZ per baris, cache dan checkpoint model tersedia di penyimpanan lokal. Gunakan tanggal run dari artefak atau log jika tersedia, catat perkiraan jika hanya memakai timestamp file.
