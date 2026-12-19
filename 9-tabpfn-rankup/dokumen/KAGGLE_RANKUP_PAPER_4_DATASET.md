# TabPFN 3.5 native dengan RankUp dan RDA resmi

Notebook aktif tahap 9 adalah [grid base model RankUp](../notebook/kaggle_tabpfn_rankup_noise_grid.ipynb).

Panduan ini mendokumentasikan konfigurasi lama yang membandingkan lima metode pada **NHANES, Wine Quality Red, Superconductivity, dan Elevators SSDKL**. Prediksi model terlatih keluar dari **decoder regresi bawaan TabPFN 3.5**. ARC adalah head tambahan resmi RankUp untuk training dan menerima representasi ICL dari TabPFN. Dengan ICL ikut dilatih, gradien ARC bisa mengubah fitur yang dibaca decoder regresi. Mode yang membekukan seluruh ICL akan memutus jalur tersebut.

| Metode | Yang dilatih |
|---|---|
| TabPFN langsung | Baseline memakai konteks label asli dan prediksi bawaan, tanpa update bobot |
| Supervised | TabPFN native, dari MAE berlabel |
| RDA | TabPFN native, dari MAE berlabel dan RDA resmi |
| RankUp | TabPFN native + ARC, dari MAE berlabel, ARC berlabel dan konsistensi ARC tanpa label |
| RankUp + RDA | TabPFN native + ARC, dengan seluruh loss RankUp dan RDA resmi |

## Jejak implementasi

Notebook menyertakan sumber penulis dari [commit 7ed6d267](https://github.com/pm25/Semi-Supervised-Regression/tree/7ed6d267783d9dc8f99ae8188b126d125bf3ab79), lisensi MIT dan konfigurasi UTKFace yang dijadikan rujukan. Training step, pembentukan logits pasangan, mask confidence, hard pseudo-target, hook RDA, cross-entropy, EMA, optimizer dan scheduler diambil dari kode itu. Adapter hanya menyambungkan representasi ICL dan output decoder TabPFN ke antarmuka loss tersebut. Bagian TabPFN untuk klasifikasi dibekukan karena tugas notebook semuanya dipelajari sebagai regresi, termasuk target ordinal.

- **Dari paper:** MAE supervised, SGD 0,01 dengan momentum 0,9 dan weight decay 0,001, batch 32 berlabel dan rasio unlabeled 7, EMA 0,999, bobot ARC 0,2, ambang 0,95, pembaruan RDA tiap 1.024 langkah dan warm-up 40%. Checkpoint dipilih berdasarkan MAE validasi EMA.
- **Adaptasi tabular:** konteks TabPFN diambil dari fold label yang berbeda dari query berlabel saat training. Konteks train dibatasi default 64 baris. Evaluasi memakai konteks seluruh label. Target diskalakan dari data berlabel; metrik dikembalikan ke unit asli. Default Kaggle menjalankan 3.072 langkah dengan epoch 1.024. Paper memakai 262.144 pada UTKFace dan 102.400 pada audio/teks. Empat dataset tabular ini merupakan eksperimen transfer.
- **View dalam notebook:** input weak dan strong identik. Ini kondisi kontrol bagi algoritme RankUp di tabular. Tidak ada augmentasi input, rotasi angular atau distilasi TabPFN pada notebook ini.

## Weak dan strong dalam paper

| Domain | Weak | Strong |
|---|---|---|
| Gambar, UTKFace | Random crop dan random horizontal flip | RandAugment |
| Audio, BVCC | Random sub-sample | Random sub-sample, mask, trim dan padding |
| Teks, Yelp | Teks asli | Back-translation |

Paper juga memakai weak augmentation untuk data berlabel pada eksperimen utama. Audio strong disesuaikan dengan tugas penilaian kualitas audio. [Lampiran A.6–A.7, hlm. 16–17](../paper/RankUp_NeurIPS_2024.pdf#page=16)

Pada tabular, jenis view bergantung metode. **DiCoM** memakai noise Gaussian aditif dan menguji regresi tabular. **VIME** memilih kolom dengan mask acak dan mengganti nilai dari sampel lain; ia memakai beberapa versi korup untuk konsistensi. **SCARF** mengambil nilai pengganti dari distribusi marginal kolom untuk pretraining contrastive. VIME dan SCARF memberi contoh operator tabular, dan tidak menetapkan augmentasi resmi untuk TabPFN RankUp. [DiCoM Lampiran B](https://link.springer.com/content/pdf/10.1007/s10994-023-06305-0.pdf#page=22) · [VIME §4.1–4.2](https://proceedings.neurips.cc/paper_files/paper/2020/file/7d97667a3e056acab9aaf653807b4a03-Paper.pdf#page=4) · [SCARF](https://openreview.net/forum?id=CuV_qYkmKb3)

## Kaggle dan arsip

1. Impor notebook dan aktifkan GPU serta Internet untuk instalasi TabPFN 10.2.0 dan checkpoint. Ekstrak [ZIP input empat dataset](../tahap9_kaggle_4_dataset.zip), unggah folder hasil ekstraksi sebagai satu Kaggle Dataset, lalu pasang lewat **Add Input**. Pertahankan struktur folder.
2. Wine dan Elevators dibagi 70/15/15 dengan seed split 42, lalu hanya label train yang dimask. Wine mempertahankan enam skor asli dan stratifikasi mask. NHANES dan Superconductivity memakai split Tahap 7.
3. Default full menghasilkan 180 skor dari 4 dataset × 3 fraksi × 3 seed × 5 metode. Native fine-tuning jauh lebih berat dari embedding beku. Untuk menjalankan dalam beberapa sesi, isi DATASETS, PERCENT_OVERRIDE atau SEED_OVERRIDE dan gunakan RUN_ID berbeda per bagian. Smoke melewati epoch nol sehingga hook RDA sempat aktif.
4. ZIP di /kaggle/working berisi console.log, training.jsonl per metode dan seed, gradient_probe.json, config dan hash input, skor CSV/JSON/Markdown, prediksi validasi dan test, mask indeks Wine/Elevators, serta snapshot kode resmi dan versi paket. Notebook mencoba membuat ZIP juga jika runner gagal. Aktifkan SAVE_CHECKPOINTS hanya jika perlu membawa bobot EMA karena ukuran checkpoint TabPFN dikalikan jumlah run.

## Notebook baseline dua metode dengan augmentasi latent

Konfigurasi lama juga membandingkan RankUp dengan RankUp + distilasi melalui Optuna. Keduanya memakai TabPFN native dan kode RankUp yang sama. Distilasi menambah MSE berbobot 1,0 pada prediksi strong terhadap guru TabPFN beku. Guru membuat prediksi bersih untuk pool train tanpa label, memakai label train sebagai konteks.

### Augmentasi dasar

Noise Gaussian relatif terhadap skala latent dipasang pada representasi query ICL tepat sebelum decoder bawaan TabPFN. Skala noise dihitung sebagai RMS embedding per baris, lalu dikalikan level augmentasi. Pada view yang sama, ARC dan decoder membaca latent yang sama-sama telah diberi noise. Weak dipakai pada batch berlabel dan jalur weak tanpa label; strong dipakai pada jalur strong tanpa label. Validasi, test, dan guru memakai input bersih.

| Parameter Optuna | Rentang |
|---|---|
| Level noise weak | 0–1 |
| Level noise strong | 0–1; nilai efektif dibatasi agar tidak lebih kecil dari weak |

Kandidat pertama memakai weak 0,10 dan strong 0,30. Ini titik awal untuk Optuna, bukan hasil eksperimen. Nilai 1 berarti simpangan baku noise sama dengan RMS latent per baris.

### Pemilihan dan evaluasi

- Optuna memakai **hanya seed training 42**, pada **1% label**, dengan RankUp tanpa distilasi sebagai metode pencarian. Default full: **20 trial × 512 langkah per dataset**. Level weak dan strong dibatasi ke kelipatan **0,01** pada rentang 0–1; strong efektif selalu ≥ weak. Pada T4 x2, dua proses menjalankan trial independen; tiap proses dibatasi ke satu GPU. Studi bersama memakai Optuna JournalStorage. Seed sampler TPE per worker adalah 42 dan 43; ini seed pengacak pencarian, bukan seed training. TPE memakai 10 startup trial, lalu melanjutkan pencarian adaptif. Pada satu GPU, runner otomatis memakai satu worker. Targetnya QWK terkalibrasi lebih tinggi untuk NHANES/Wine Quality Red dan MSE lebih rendah untuk Superconductivity/Elevators, seluruhnya di validasi. Checkpoint tiap trial tetap dipilih dengan MAE validasi seperti runner dasar. Test tidak diprediksi selama tuning.
- Default notebook memilih **keempat dataset**: 80 trial tuning (20 per dataset), lalu 72 run evaluasi. Durasi ini berisiko melewati batas sesi Kaggle 12 jam. Jika perlu menyelesaikan tanpa timeout, batasi `DATASETS` ke satu atau dua dataset per sesi; tiap dataset memiliki 20 trial tuning dan 18 run evaluasi. Dua T4 mengurangi waktu dinding, bukan jumlah komputasi.
- Mode smoke memakai dua trial × 32 langkah sebelum dua run 200 langkah pada 1% dan seed 42. Pilih satu DATASETS untuk membatasi biaya. Untuk tuning saja, pakai TUNE_ONLY=True; di sesi kerja Kaggle yang sama, lanjutkan dengan TUNE_ONLY=False dan konfigurasi lain serta RUN_ID yang sama agar studi dipakai ulang.
- [ZIP input empat dataset](../tahap9_kaggle_4_dataset.zip) tetap menjadi input tunggal. Setiap ZIP hasil sesi memuat studi Optuna (JournalStorage, trials.csv, konfigurasi terbaik, dan log per trial), konfigurasi augmentasi per run, log, skor, prediksi, dan selisih_distilasi_vs_rankup.csv. Delta adalah skor distilasi dikurangi skor RankUp pada seed yang sama. Delta MAE/MSE negatif dan delta QWK/Spearman positif berarti perbaikan.
