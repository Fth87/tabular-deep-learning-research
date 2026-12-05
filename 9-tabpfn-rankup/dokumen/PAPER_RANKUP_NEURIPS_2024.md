# RankUp · Paper NeurIPS 2024

**Pin-Yen Huang, Szu-Wei Fu, dan Yu Tsao.** *RankUp: Boosting Semi-Supervised Regression with an Auxiliary Ranking Classifier*. Advances in Neural Information Processing Systems 37, 2024. arXiv:2410.22124.

- [PDF lengkap lokal, 25 halaman](../paper/RankUp_NeurIPS_2024.pdf), termasuk lampiran A.1–A.13 dan checklist NeurIPS.
- [Halaman resmi NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c26a8494fe31695db965ae8b7244b7c1-Abstract-Conference.html) · [HTML lengkap dan lampiran](https://arxiv.org/html/2410.22124v1)
- [Kode, konfigurasi, dan log penulis](https://github.com/pm25/Semi-Supervised-Regression) · [Dataset dan pembagian dari penulis](https://github.com/pm25/Regression-Datasets)

## Apa yang dipelajari RankUp?

Model regresi biasanya menghasilkan satu angka per contoh. RankUp menambahkan **Auxiliary Ranking Classifier (ARC)** supaya model juga bisa menjawab “mana dari dua contoh ini yang targetnya lebih tinggi?”. Jawaban terhadap pasangan punya dua kemungkinan dan probabilitasnya bisa dipakai untuk menyaring pseudo-target. Head regresi dan ARC memakai representasi yang sama, sehingga loss urutan ikut melatih representasi yang dibaca head regresi. [Figur 1 dan §3.1–3.2](https://arxiv.org/html/2410.22124v1#S3)

~~~text
                          ┌─ Head regresi → prediksi nilai
Input → encoder bersama ─┤
                          └─ Head ARC → probabilitas urutan dua contoh

Label asli       → nilai asli dan urutan asli
Data tanpa label → weak ARC → pseudo-urutan lolos ambang → latih strong ARC
~~~

### 1. ARC untuk data berlabel

Head ARC menghasilkan dua logit per contoh. Untuk pasangan $i,j$, paper menghitung $\operatorname{softmax}(r(x_i)-r(x_j))$. Target pasangan berasal dari perbandingan $y_i$ dan $y_j$. Cross-entropy mendorong probabilitas tinggi pada arah urutan yang benar. Dalam formulasi RankNet yang dirujuk paper, pasangan seri mendapat target lunak setengah untuk tiap arah. Implementasi MLP proyek juga memakai target $[0{,}5,0{,}5]$ saat dua label sama. [Persamaan 1–3 dan Algoritme 1](https://arxiv.org/html/2410.22124v1#S3.SS2) · [Kode ARC proyek](../../8-tabpfn-ssl/kode/tabpfn_rankup.py#L127)

### 2. ARC untuk data tanpa label

1. Buat dua versi dari batch yang sama, **weak** dan **strong**.
2. Hitung probabilitas urutan setiap pasangan dari weak. Ambil kelas dengan probabilitas tertinggi sebagai pseudo-urutan.
3. Gunakan pasangan dengan confidence sekitar **0,95 atau lebih tinggi**, sesuai operator ambang pada implementasi. Contoh, jika weak menilai $y_i>y_j$ dengan peluang 0,97, arah tersebut menjadi target pasangan yang sama pada strong.
4. Bandingkan prediksi strong dengan pseudo-urutan lewat cross-entropy. Gradien masuk lewat strong, dan kedua jalur memakai parameter yang sama pada langkah berikutnya.

Dalam Algoritme 1, loss yang sudah dikalikan mask dibagi dengan jumlah seluruh pasangan dalam batch. Karena itu, banyaknya pasangan yang lolos ambang ikut menentukan besarnya sinyal tanpa label. Di proyek, statistik ini dicatat sebagai `rankup_acceptance`. [Algoritme 1, hlm. 5](../paper/RankUp_NeurIPS_2024.pdf#page=5) · [Kode penulis](https://github.com/pm25/Semi-Supervised-Regression/tree/main/semilearn/algorithms/rankup)

### 3. RDA sebagai tambahan opsional

**Regression Distribution Alignment (RDA)** memakai prediksi numerik dari head regresi. Ia mengurutkan label asli, melakukan interpolasi agar panjangnya sama dengan jumlah pseudo-label, mengurutkan pseudo-label berdasarkan prediksi saat ini, lalu mengganti nilainya dengan nilai label yang bersesuaian menurut urutan. Head regresi dilatih mendekati angka hasil penyelarasan itu. Paper menaikkan bobot loss secara bertahap, menyimpan tabel pseudo-label untuk mengurangi inferensi berulang, dan dapat memperbarui penyelarasan setiap beberapa langkah. [Figur 2, Persamaan 4–5, §3.3–3.5](https://arxiv.org/html/2410.22124v1#S3.SS3)

RDA mengandalkan dua hal. Distribusi label train berlabel perlu cukup mewakili pool tanpa label, dan urutan prediksi awal perlu cukup akurat. Target dengan sedikit nilai unik bisa menghasilkan banyak angka yang sama setelah penyelarasan. Paper mencontohkan Yelp, tempat penambahan RDA menurunkan Spearman meski MAE membaik. Ini relevan untuk NHANES dan Wine Quality Red yang punya sedikit tingkat ordinal. [Lampiran A.1](https://arxiv.org/html/2410.22124v1#A1.SS1)

### 4. Loss total dalam paper

$$
\mathcal L =
\mathcal L_{\mathrm{reg,sup}}
+\omega_{\mathrm{ARC}}
  (\mathcal L_{\mathrm{ARC,sup}}+\omega_{\mathrm{ulb}}\mathcal L_{\mathrm{ARC,unl}})
+\omega_{\mathrm{RDA}}\mathcal L'_{\mathrm{RDA}}.
$$

Tabel 8–9 mencatat MAE sebagai objective regresi, bobot ARC 0,2, bobot relatif ARC tanpa label 1,0, confidence 0,95, dan rasio batch tanpa label terhadap berlabel 7. `RankUp` pada tabel hasil memakai ARC, sedangkan `RankUp + RDA` menambahkan suku RDA. [Persamaan 6](https://arxiv.org/html/2410.22124v1#S3.SS6) · [Tabel 8–9, hlm. 18](../paper/RankUp_NeurIPS_2024.pdf#page=18)

## Protokol dan hasil asli

| Dataset | Tugas dan model | Anggaran berlabel |
|---|---|---|
| UTKFace | Estimasi umur dari gambar, Wide ResNet-28-2 dari awal | 50 dan 250, ditambah 2.000 di lampiran |
| BVCC | Penilaian kualitas audio, Whisper-base pretrained | 250 |
| Yelp Review | Prediksi rating dari teks, BERT-Small pretrained | 250 |

Paper menjalankan tiga seed **0, 1, 2** dan melaporkan **MAE, R², Spearman (SRCC)**. Label dipilih dari train, dan sisa pool train menjadi data tanpa label. UTKFace memakai holdout test; BVCC dan Yelp memakai split evaluasi sebagaimana dijelaskan di Lampiran A.11. Jumlah contoh BVCC di laporan berbeda satu antara caption Tabel 2 (4.975) dan Lampiran A.11 (4.974), jadi rujuk split rilis penulis jika mereplikasi. [§4.1](https://arxiv.org/html/2410.22124v1#S4.SS1) · [Lampiran A.10–A.11, hlm. 17](../paper/RankUp_NeurIPS_2024.pdf#page=17)

| Kondisi | Supervised MAE ↓ | RankUp MAE ↓ | RankUp + RDA MAE ↓ |
|---|---:|---:|---:|
| UTKFace, 50 label | 14,13 ± 0,56 | 9,96 ± 0,62 | 9,33 ± 0,54 |
| UTKFace, 250 label | 9,42 ± 0,16 | 7,06 ± 0,11 | 6,57 ± 0,18 |
| UTKFace, 2.000 label | 6,28 ± 0,06 | 5,61 ± 0,07 | 5,51 ± 0,07 |
| BVCC, 250 label | 0,533 ± 0,006 | 0,470 ± 0,012 | 0,463 ± 0,013 |
| Yelp Review, 250 label | 0,723 ± 0,023 | 0,661 ± 0,018 | 0,632 ± 0,009 |

Pada UTKFace 50 label, **RDA saja** memberi MAE 14,34, dibanding 14,13 untuk supervised dan 9,96 untuk ARC. Pada Yelp, **Spearman RankUp 0,829** turun menjadi **0,810** dengan RDA. Karena itu, baca MAE dan Spearman bersama saat menilai komponen yang mengubah nilai sekaligus urutan. [Tabel 1, hlm. 8](../paper/RankUp_NeurIPS_2024.pdf#page=8) · [Tabel 2, hlm. 9](../paper/RankUp_NeurIPS_2024.pdf#page=9) · [Tabel 4 dan 6, lampiran](https://arxiv.org/html/2410.22124v1#A1)

## Pemetaan ke TabPFN RankUp Tahap 9

| Komponen | Paper asli | Implementasi proyek |
|---|---|---|
| Representasi | Backbone gambar, audio atau teks menyiapkan fitur bersama | TabPFN 3.5 beku menghasilkan embedding; MLP student dilatih dari awal |
| Prediksi utama | Head regresi dengan MAE | Head regresi dengan MSE pada target yang diskalakan memakai label train |
| ARC | Urutan berlabel dan konsistensi weak/strong | Dua head di atas MLP yang sama. Bobot 0,2 untuk ARC berlabel dan 0,2 untuk ARC tanpa label, dengan confidence $\geq 0{,}95$ |
| Augmentasi | Operator sesuai modalitas, termasuk weak untuk data berlabel | Varian angular memutar view strong di embedding atau hidden. Varian dasar memakai embedding yang sama untuk dua forward dan dropout MLP tetap aktif saat training |
| Target numerik tambahan | RDA opsional melalui penyelarasan distribusi | Distilasi opsional dengan MSE terhadap prediksi teacher TabPFN. Runner ini tidak menjalankan prosedur RDA |
| Evaluasi | MAE, R², Spearman | NHANES memakai QWK terkalibrasi dan ordinal MAE; Superconductivity memakai MSE. Tahap 9 juga sudah menyimpan data mentah Wine Quality Red dan Elevators SSDKL |

Salah satu perbedaan yang perlu dijaga saat menulis laporan adalah **RankUp belajar arah urutan**, sedangkan **distilasi belajar nilai dari teacher TabPFN**. Kalibrasi QWK pada validasi juga punya tujuan berbeda dari RDA, karena kalibrasi memetakan prediksi numerik ke kelas untuk evaluasi dan RDA menghasilkan target numerik selama training. [Runner proyek](../../8-tabpfn-ssl/kode/tabpfn_rankup.py#L150) · [Kalibrasi proyek](../../8-tabpfn-ssl/kode/tabpfn_konteks.py#L244)

Untuk mengukur tambahan RankUp, bandingkan `mlp_rankup` dengan `mlp_sup`, dan `mlp_rankup_distill` dengan `mlp_distill` menggunakan split dan mask identik. Putuskan varian melalui validasi, lalu laporkan test untuk varian itu serta `rankup_acceptance`. Untuk ordinal, periksa juga kinerja pada kelas langka dan jumlah pasangan seri. Hasil asli RankUp memberi dasar metode, sedangkan bukti transfer ke data tabular berasal dari eksperimen proyek. [Rancangan Tahap 9](../README.md) · [Riset dataset](RISET_DATASET_SSL_ORDINAL_REGRESI.md) · [Hasil Tahap 8](../../8-tabpfn-ssl/output/hasil_tabpfn_rankup_all_full_ace27a3df9/ringkasan.md)
