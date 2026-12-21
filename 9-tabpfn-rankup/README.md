# Tahap 9 · TabPFN RankUp untuk ordinal dan regresi

Fokus tahap ini adalah mengukur kontribusi **RankUp** dengan backbone dan decoder native TabPFN 3.5. Base model memakai noise Gaussian pada latent ICL. Grid validasi menguji semua pasangan weak dan strong.

| Dataset | Tugas | Metrik utama |
|---|---|---|
| NHANES | Ordinal, dipelajari sebagai regresi | QWK terkalibrasi ↑ |
| Wine Quality Red | Ordinal, dipelajari sebagai regresi | QWK terkalibrasi ↑ |
| Superconductivity | Regresi kontinu | MSE ↓ |
| Elevators SSDKL | Regresi kontinu | MSE ↓ |

## Rencana eksperimen augmentasi latent

Eksperimen lanjutan memakai **TabPFN 3.5 + `rankup_distill`** dengan augmentasi pada representasi latent sebelum decoder native. Teacher TabPFN dibekukan untuk memberi target prediksi; student TabPFN dilatih dengan loss RankUp dan distilasi. Cakupannya empat dataset di atas dan tiga jumlah label: **1%, 10%, lalu 30%**.

Delapan operator masuk rencana: Gaussian, zero-out, SCARF, TabCutMix, dropout, angular, serta adaptasi latent TabCutMix Plus dan range-limited. F-noise, `advrot`, dan `headrot` tidak dimasukkan.

Untuk tiap persentase, cari pasangan weak/strong terbaik dari validation, lalu kunci parameternya dan latih ulang dengan seed 42, 123, dan 456. Test hanya dipakai untuk evaluasi akhir. Semua metode memakai `rankup_distill`; tidak ada run RankUp tanpa distilasi atau run tanpa augmentasi.

| Gelombang pencarian | Akun 1 | Akun 2 | Akun 3 | Akun 4 |
|---|---|---|---|---|
| 1 | Gaussian | Zero-out | SCARF | TabCutMix |
| 2 | Dropout | Angular | TabCutMix Plus | Range-limited |

Setiap akun menangani satu augmentasi untuk **keempat dataset** pada persentase yang sedang dikerjakan. Selesaikan 1% sebelum pindah ke 10%, lalu 30%. Notebook siap unggah: [panduan dan pembagian akun](notebook/rankup_distill/README.md) · [ZIP delapan notebook umum](notebook/rankup_distill_notebooks.zip) · [ZIP notebook 10% dan 30%: satu run otomatis](notebook/rankup_distill_10_30.zip). Grid Gaussian lama tanpa distilasi tetap menjadi pembanding; sekarang ada grid `rankup_distill` Gaussian 1% yang parsial. Run grid lama memerlukan **5 jam 13 menit 27 detik** di T4 x2; distilasi menambah biaya menghitung target teacher, jadi ukur ulang dengan smoke run.

### Status output saat ini

| Operator | Hasil pencarian 1% | Status run Kaggle |
|---|---:|---|
| Gaussian | 70/80 skor validation | ✅ Selesai |
| Dropout | 62/80 skor validation | ✅ Selesai |
| Angular | 64/80 skor validation | ✅ Selesai; grid 20 pasangan/dataset |
| Range-limited | 74/80 skor validation | ✅ Selesai |
| SCARF | 73/80 skor validation | ✅ Selesai |
| TabCutMix | 74/80 skor validation | ✅ Selesai |
| TabCutMix Plus | 71/80 skor validation | ✅ Selesai |
| Zero-out | 57/80 skor validation | ✅ Selesai |

Run Kaggle untuk semua delapan operator sudah selesai pada 1% dan seed 42; setiap grid memuat 20 pasangan per dataset. Pencarian 10%/30% dan training akhir tiga seed belum dimulai. Grid Gaussian lama 80/80 memakai RankUp tanpa distilasi, jadi tidak dihitung untuk rencana ini. [Rincian ZIP dan status per operator](dokumen/RENCANA_TRAINING_RANKUP_AUGMENTASI.md#berkas-hasil-yang-sudah-diperiksa).

Lihat [rencana rinci, tabel status implementasi, dan hasil yang tersedia](dokumen/RENCANA_TRAINING_RANKUP_AUGMENTASI.md). Runner dan notebook mendukung pencarian delapan operator dengan `rankup_distill`; hasil 1% tersedia untuk semua operator.

## Riset dataset pembanding

[Data mentah Wine Quality Red dan Elevators SSDKL](dataset/README.md) sudah tersedia.

Baca [riset dataset ordinal dan regresi](dokumen/RISET_DATASET_SSL_ORDINAL_REGRESI.md), [bukti ordinal per paper](dokumen/BUKTI_SSL_ORDINAL.md), [bukti regresi per paper](dokumen/BUKTI_SSL_REGRESI.md), dan [indeks paper](paper/README.md).

## Metode dan perbandingan

[Paper RankUp, penjelasan metode, dan pemetaan ke kode Tahap 9](dokumen/PAPER_RANKUP_NEURIPS_2024.md).

Di eksperimen tahap 8, TabPFN 3.5 beku dan MLP dilatih dari awal. Notebook baseline native tahap 9 memakai decoder TabPFN, bukan MLP eksternal. Head ARC pada RankUp mempelajari urutan pasangan; pada data tanpa label, pseudo-urutan weak dipakai pada jalur strong saat confidence mencapai 0,95. Varian distilasi menambah target numerik dari prediksi TabPFN beku.

| Pertanyaan | Varian | Kontrol |
|---|---|---|
| Tambahan RankUp tanpa distilasi | `mlp_rankup` | `mlp_sup` |
| Tambahan RankUp saat distilasi aktif | `mlp_rankup_distill` | `mlp_distill` |
| Tambahan distilasi saat RankUp aktif | `mlp_rankup_distill` | `mlp_rankup` |
| Efek rotasi hidden dengan RankUp dan distilasi | `mlp_rankup_distill_hidden` | `mlp_rankup_distill` |
| Posisi rotasi | `mlp_rankup_distill_embedding` | `mlp_rankup_distill_hidden` |

Gunakan `tabpfn` dalam run yang sama sebagai baseline langsung. Untuk perbandingan pertama, pasangkan baris `mlp_rankup` dan `mlp_sup` dari `skor_per_run.csv` berdasarkan dataset, fraksi dan seed. Perbandingan lain sudah ada di `selisih_berpasangan.csv`. Baca `rankup_acceptance` untuk melihat berapa banyak pasangan tanpa label lolos ambang. Pilih metode dan checkpoint berdasarkan validasi, lalu laporkan test untuk pilihan yang sama.

Pada tahap 8, eksperimen terpisah memakai `mlp_rankup_distill` dengan TabPFN beku sebagai teacher dan MLP sebagai student. Rencana tahap 9 memakai student TabPFN native yang jalur regresinya ikut dilatih. [Skor tahap 8](../8-tabpfn-ssl/output/hasil_tabpfn_rankup_all_full_ace27a3df9/ringkasan.md)

## Jalankan base model di Kaggle

Impor [notebook grid RankUp](notebook/kaggle_tabpfn_rankup_noise_grid.ipynb) dan pasang [ZIP input empat dataset](tahap9_kaggle_4_dataset.zip) setelah diekstrak. Aktifkan GPU dan Internet.

Setiap weak dari 0,1 sampai 0,5 dipasangkan dengan setiap strong dari 0,6 sampai 0,9 pada kelipatan 0,1. Default menjalankan 20 pasangan per dataset, empat dataset, seed 42, 1% label, dan 512 langkah per pasangan. Unduh ZIP hasil untuk membaca `validation_grid.csv`.

[Progres dan hasil tahap 8](../8-tabpfn-ssl/dokumen/PROGRES_DAN_HASIL_TAHAP_8.md)
