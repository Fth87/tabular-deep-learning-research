# TabPFN 3.5 native dengan RankUp dan RDA resmi

[Notebook Kaggle](../notebook/kaggle_tabpfn_rankup_paper_4_dataset.ipynb) membandingkan lima metode pada **NHANES, Wine Quality Red, Superconductivity, dan Elevators SSDKL**. Prediksi model terlatih keluar dari **decoder regresi bawaan TabPFN 3.5**. ARC adalah head tambahan resmi RankUp untuk training dan menerima representasi ICL dari TabPFN. Dengan ICL ikut dilatih, gradien ARC bisa mengubah fitur yang dibaca decoder regresi. Mode yang membekukan seluruh ICL akan memutus jalur tersebut.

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

## Notebook khusus RankUp dan distilasi

Gunakan [notebook baseline dua metode](../notebook/kaggle_tabpfn_rankup_base_vs_distill.ipynb) untuk mengisolasi kontribusi distilasi. Varian rankup_distill menjalankan training step RankUp yang sama dan mengambil prediksi numerik dari forward strong yang sudah dilakukan training step. Target teacher dihitung sekali per grup dari TabPFN 3.5 beku dengan konteks label asli train. MSE dihitung pada skala target training dengan bobot DISTILL_WEIGHT, default 1,0.

Grid full berisi 4 dataset × 3 fraksi × 3 seed × 2 metode = 72 skor. Grid smoke memakai 200 langkah, seed 42, 1% label; pilih satu DATASETS untuk run yang lebih kecil. Input sama dengan notebook lima metode. ZIP hasil menambah teacher_unlabeled.npz dan selisih_distilasi_vs_rankup.csv. Delta didefinisikan sebagai skor distilasi dikurangi skor RankUp, dengan seed yang sama. Delta MAE/MSE negatif dan delta QWK/Spearman positif berarti perbaikan.
