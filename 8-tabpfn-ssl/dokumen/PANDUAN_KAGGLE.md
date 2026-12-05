# Panduan notebook tahap 8

## Benchmark SSL dengan graf train

Jalankan [notebook benchmark SSL](../notebook/kaggle_tabpfn_ssl_benchmark.ipynb) dengan GPU dan Internet aktif serta dataset Kaggle yang memuat isi `7-tabpfn-latent/kaggle_data.zip`. Mode default `pilot` memakai tiga subset label 1% per dataset. Mode `full` memakai lima subset per dataset pada masing-masing fraksi 1%, 10%, dan 30%. Subset tambahan sudah tertanam di notebook.

Bandingkan `ssl_ensemble` dengan `tabpfn` untuk melihat peningkatan total dan dengan `supervised_ensemble` untuk mengukur tambahan dari baris tanpa label. Perbandingan `residual_ssl` dengan `residual_labeled` menguji kontribusi graf. Perbandingan `selftrain_graph` dengan `selftrain_teacher` menguji koreksi target pada baris pseudo-label yang sama.

ZIP `hasil_ssl_benchmark_*.zip` memuat ringkasan Markdown, selisih per subset label, bobot campuran terpilih, dan prediksi. Metrik utama ialah QWK terkalibrasi untuk NHANES, macro-F1 untuk Pen Digits, dan MSE untuk Superconductivity.

## Yang berubah setelah membaca hasil tahap 7

- **NHANES:** teacher 3.5 dengan kalibrasi validation mencapai QWK test 0,274 / 0,338 / 0,424. Angular dan SCARF diuji ulang dengan QWK terkalibrasi di semua head. QWK mentah, Spearman, dan MSE tetap disimpan.
- **Pen Digits:** SCARF menempati urutan pertama di validation 3.5 pada ketiga fraksi label. SSR-RCUS, termasuk varian input zero-out, masih menjadi pembanding kuat saat label sedikit.
- **Superconductivity:** 2.5 unggul pada 1% label dan 3.5 pada 10%/30%. TabCutMix adalah head 3.5 terbaik di validation pada 1%, sementara angular merusak MSE. Keduanya diikutkan untuk mengukur apakah ICS mengungguli operator yang sesuai maupun yang terlalu kuat.

Hasil lengkap dan protokol aslinya ada di [perbandingan tahap 7 dan tahap 4–6](../../7-tabpfn-latent/RINGKASAN_2_5_DAN_3_5.md).

## Perbandingan utama

| Pertanyaan | Perbandingan dengan split, seed, embedding, dan head yang sama |
|---|---|
| Apakah unlabeled membantu? | `head_distill` dan `head_match` masing-masing vs `head_sup`. `tabpfn` menjadi patokan label-only. |
| Metode SSL mana yang lebih baik? | Distilasi teacher TabPFN vs self-training EMA, pertama pada view identik, lalu dengan Gaussian atau ICS yang sama. |
| Apakah ICS memberi nilai tambah? | `ics_distill_70` vs `head_distill`, dan `ics_match_70` vs `head_match`. |
| Apakah ICS lebih baik dari operator sebelumnya? | ICS vs Gaussian, dropout, F-noise, TabCutMix, angular, dan SCARF pada distilasi. Pada EMA, pembandingnya Gaussian. |
| Pengaruh ICS pada split berlabel? | `ics_sup` vs `head_sup`; `ics_both_70` vs `ics_sup` dan `ics_distill_70`. |

Self-training memakai EMA head dengan decay 0,99. Ketiga varian EMA memakai target yang sama jenisnya. Klasifikasi memakai hard pseudo-label saat confidence ≥ 0,95. Regresi dan ordinal memakai target kontinu EMA. Sampel batch dikendalikan per seed, dan semua varian SSL mendapat pool unlabeled yang sama, maksimum 5.000 baris per grup.

## Jalankan di Kaggle

1. Impor [`kaggle_tabpfn_konteks.ipynb`](../notebook/kaggle_tabpfn_konteks.ipynb) dan tambahkan dataset Kaggle tahap 7 yang berisi `label_01/`, `label_10/`, dan `label_30/`. Aktifkan **GPU T4 x2** dan **Internet On**. Notebook memakai `tabpfn==10.2.0` dan checkpoint 3.5 seperti log tahap 7. [Bobot TabPFN-3.5](https://huggingface.co/Prior-Labs/tabpfn_3_5)
2. Jalankan dengan `RUN_SMOKE = True`. Smoke menjalankan 45 run kecil di NHANES 10%, Pen Digits 1%, dan Superconductivity 30%, seed 42. Anggarannya dua view, maksimum 512 unlabeled, dan 200 langkah. Superconductivity 30% tetap memuat konteks 4.501 label sebelum subsetting.
3. Setelah smoke lulus, set `RUN_FULL = True` untuk **405 run utama** pada 27 grup. Untuk mengukur satu grup dengan anggaran penuh lebih dulu, isi `FULL_ARGS` dengan `["--datasets", "superconductivity", "--percents", "30", "--seeds", "42"]`, lalu kosongkan lagi untuk melanjutkan sisanya. `RUN_ABLATIONS = True` menambahkan 63 run kekuatan konteks (ρ 0,5 / 0,9 / acak) dengan cache yang sama.
4. Jalankan ekspor dan simpan `hasil_tabpfn_konteks.zip` dari **Output**. Untuk melanjutkan dari sesi baru, tambahkan arsip sebagai input dan isi `RESUME_ZIP`. `EXPORT_CACHE = True` ikut menyimpan cache embedding. Gunakan arsip dari revisi notebook ini.

## Baca hasil

- `pilihan_validation.csv` memilih metode per dataset dan fraksi label dari rerata ketiga seed, lalu melaporkan test metode terpilih. Tabel menunjukkan baseline label-only, SSL tanpa augmentasi eksplisit, SSL dengan augmentasi, dan pilihan SSL keseluruhan.
- `ringkasan.md` memuat efek berpasangan tiap perbandingan di atas. QWK terkalibrasi dipilih dan dihitung memakai validation. QWK mentah, Spearman, dan MSE tetap tersimpan bersama prediksi.
- `pembanding_historis.csv` membawa RankUp tahap 5, SSR-RCUS/RankUp tahap 6, dan TabPFN 2.5/3.5 ke laporan Kaggle. Metode historis terpilih memakai validation dari tahap asal. Tabel NHANES lintas tahap memakai QWK mentah di kedua sisi dan mempertahankan perbedaan protokol masing-masing.
- `prediksi/` menyimpan validation/test tiap run. `diagnostik/` menyimpan perubahan prediksi ICS dan rotasi pada cosine yang sama, beserta drift teacher. Diagnostik ini menjelaskan mekanisme dan melengkapi perbandingan akurasi.

Kode ada di [`tabpfn_konteks.py`](../kode/tabpfn_konteks.py) dan [`ringkas.py`](../kode/ringkas.py). Jalankan `python 8-tabpfn-ssl/kode/buat_notebook.py` dari root repo setelah mengubah sumber agar notebook membawa kode dan referensi terbaru.

## Pilot CF-MIC di Kaggle

1. Impor [`kaggle_tabpfn_loop.ipynb`](../notebook/kaggle_tabpfn_loop.ipynb), pasang dataset split tahap 7, aktifkan **GPU** dan **Internet**, lalu klik **Run All**.
2. Mode bawaan `pilot` memakai **TabPFN 3.5**, 1% label, tiga dataset, dan seed **42, 123, 456**. Setiap grup mencatat 9 hasil: baseline langsung, 2 putaran loop hard, 2 putaran loop sampling, dan 4 rerata kumulatif CF-MIC. Perbandingan utama CF-MIC memakai hasil dengan empat imputasi. Ubah ke `smoke` untuk satu seed, atau ke `full` untuk menambah 10% dan 30% label. TabICLv2 bisa diaktifkan terpisah.
3. Unduh `hasil_tabpfn_loop_<mode>_<id>.zip`. ZIP berisi `ringkasan.md`, `copy_rate.csv`, konfigurasi, JSONL, dan NPZ prediksi serta diagnostik. Pakai `RESUME_ZIP` untuk melanjutkan dari ZIP dengan konfigurasi yang sama. Jika worker berhenti di tengah run, sel ekspor bisa dijalankan tersendiri untuk menyimpan hasil parsial.

Pilot memakai pool tanpa label yang sama untuk semua metode pada setiap grup, dengan batas **5 baris tanpa label per 1 baris berlabel**. CF-MIC membagi pool menjadi dua fold berdasarkan kelas prediksi atau urutan median dari baseline. Satu putaran refresh memprediksi tiap fold dari konteks yang hanya memuat fold lain. Prediksi akhir merata-ratakan empat konteks yang dibentuk sesudah refresh. Sampling memakai probabilitas kelas untuk Pen Digits, level terdekat dari grid kuantil untuk NHANES, dan interpolasi kuantil untuk Superconductivity.

Copy rate membandingkan pseudo-label yang dimasukkan dengan prediksi ulang untuk ID baris yang sama. Klasifikasi memakai kecocokan argmax, ordinal memakai kecocokan level terdekat, dan regresi memakai kecocokan median dengan toleransi numerik serta mencatat selisih absolut rata-rata. Selisih itu melengkapi copy rate pada target kontinu. Hasil pilot dibandingkan dari validasi; QWK terkalibrasi NHANES memakai batas kelas dari validasi.

Untuk membuat ulang notebook setelah mengedit runner, jalankan `python 8-tabpfn-ssl/kode/buat_notebook_loop.py` dari root proyek.

## Eksperimen lanjutan distilasi dan RankUp di Kaggle

Impor [`kaggle_tabpfn_rankup.ipynb`](../notebook/kaggle_tabpfn_rankup.ipynb) dan pasang split tahap 7. Aktifkan **GPU** dan **Internet**. Notebook mengunduh bobot TabPFN 3.5 dan menyimpan hasilnya sebagai ZIP.

| Paket | Perbandingan |
|---|---|
| `core` | TabPFN langsung, MLP supervised, tiga varian distilasi, empat kombinasi RankUp × distilasi × angular sesuai rancangan, dan satu varian RankUp + distilasi dengan angular di embedding |
| `student` | Linear head, MLP, dan TabM menerima embedding yang sama. Ada kontrol supervised dan distilasi di setiap model. Angular di hidden tersedia untuk MLP dan TabM. |
| `imbalance` | CE biasa vs weighted CE pada label train Pen Digits, dengan kontrol MLP supervised dan distilasi + angular. |
| `all` | Seluruh paket dalam satu grid. |

`MODE = "pilot"` dan `PACK = "core"` adalah bawaan, dengan **1% label dan seed 42, 123, 456**. Total 90 hasil mencakup 9 baseline prediksi langsung. `smoke` menjalankan seed 42 selama 200 langkah. `full` menambahkan 10% dan 30% label. Bobot TabPFN beku di seluruh paket.

Untuk NHANES dan Superconductivity, RankUp menambahkan ARC berlabel dan konsistensi urutan pada pasangan tanpa label. Pen Digits memakai RankUp-CLS dengan pseudo-label kelas. Bobot loss RankUp **0,2** dan ambang **0,95** mengikuti konfigurasi tahap 5. Distilasi berbobot **1,0** seperti tahap 8. Jika keduanya aktif, student memakai target prediksi TabPFN dan target konsistensi dari jalur weak secara bersamaan. Semua rotasi memakai cosine **0,30–0,50** di satu posisi per varian.

Arsip memuat `ringkasan.md`, `skor_per_run.csv`, `selisih_berpasangan.csv`, dan prediksi per run. NHANES memakai QWK terkalibrasi untuk memilih checkpoint; QWK mentah, Ordinal MAE, akurasi, dan Spearman juga diekspor. Fine-tuning TabPFN end-to-end masih terpisah karena ekstraksi saat ini menghasilkan NumPy tanpa jalur gradien.

Untuk membangun ulang notebook, jalankan `python 8-tabpfn-ssl/kode/buat_notebook_rankup.py` dari root proyek.

## Pen Digits: fitur lintasan dan seleksi pseudo-label

Impor [notebook Kaggle](../notebook/kaggle_tabpfn_pendigits.ipynb), tambahkan dataset split tahap 7, aktifkan **GPU** serta **Internet**, dan jalankan semua sel. Mode bawaan `pilot` mencatat **15 hasil** pada 1% label dari seed 42, 123, dan 456. Mode `smoke` memakai satu seed. Mode `full` menambah 10% dan 30% label.

| Varian | Masukan TabPFN | Data tanpa label yang dimasukkan ke konteks |
|---|---|---|
| `tabpfn` | 16 fitur sebelumnya | — |
| `tabpfn_loop_hard_k1` | 16 fitur sebelumnya | Seluruh pool dengan pseudo-label argmax |
| `tabpfn_trajectory` | 16 fitur sebelumnya + 30 fitur lintasan | — |
| `tabpfn_selected` | 16 fitur sebelumnya | Pseudo-label yang lolos seleksi |
| `tabpfn_trajectory_selected` | 16 fitur sebelumnya + 30 fitur lintasan | Pseudo-label yang sama dengan `tabpfn_selected` |

Lintasan dihitung dari koordinat sebelum standardisasi dengan [parameter train pool](../kode/pendigits_coordinate_scaler.json) yang cocok dengan split tahap 7. Fitur tambahan meliputi selisih koordinat, arah segmen, panjang lintasan, dan log rasio lebar terhadap tinggi. Input baseline memakai matriks yang sama seperti eksperimen sebelumnya.

Kedua prediksi untuk pool tanpa label dibuat dengan konteks train berlabel. Seleksi mengambil baris jika kedua model setuju dan confidence masing-masing **≥ 0,95**. Jika satu kelas melebihi kuota dari proporsi label training, baris dengan confidence gabungan tertinggi masuk lebih dulu. Semua varian SSL memakai pool yang sama (maksimal **5 baris tanpa label per satu label**, dengan batas 5.000). TabPFN membuat prediksi akhir setelah satu pembaruan konteks.

ZIP memuat ringkasan Macro-F1 validasi dan test, selisih berpasangan, prediksi, serta diagnostik baris yang lolos seleksi. Jalankan `python 8-tabpfn-ssl/kode/buat_notebook_pendigits.py` untuk membangun ulang notebook setelah mengedit runner.
