# Dataset benchmark untuk SSL tabular ordinal dan regresi

Audit literatur untuk Tahap 9, 5 Desember 2026. Fokusnya studi yang benar-benar melatih dengan sebagian label train disembunyikan. Audit ini mencatat paper, versi dataset, dan aturan evaluasi supaya hasilnya bisa dirujuk saat memilih dataset TabPFN RankUp.

## Keputusan untuk Tahap 9

| Tujuan | Dataset | Alasan dan sumber |
|---|---|---|
| Pertahankan acuan ordinal | **NHANES** | Dataset ordinal asli di TOC-UCO, 5.223 baris, 30 fitur dan lima tingkat. Sudah ada split dan hasil tahap 8. [TOC-UCO §4.2.8 dan tabel dataset](https://github.com/ayrna/tocuco#originally-oc-datasets) · [Hasil tahap 8](../../8-tabpfn-ssl/output/hasil_tabpfn_rankup_all_full_ace27a3df9/ringkasan.md) |
| Tambah ordinal asli untuk pembanding paper | **Wine Quality Red**, lalu **LEV atau SWD** | Wine Quality memiliki skor sensorik berurutan. LEV/SWD punya bukti dari studi ordinal SSL; LEV sudah ada di proyek. Simpan versi mentah dan versi penggabungan tiga kelas sebagai kondisi berbeda. [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) · [Tsuchiya dkk. §6](https://arxiv.org/html/1901.11351v2#S6) · [Data LEV proyek](../../3-pembanding-ssl/dataset/oc05_lev.csv) |
| Tambah ordinal yang lebih besar | **Melbourne Airbnb** | Sebanyak 20.036 baris, 48 fitur, 10 tingkat pada TOC-UCO. Cocok untuk melihat apakah temuan NHANES bertahan ketika ukuran dan jumlah kelas berubah. Ini perluasan dengan protokol SSL proyek. [TOC-UCO §4.2.10](https://arxiv.org/html/2507.17348v2#S4.SS2.SSS10) |
| Tambah pembanding ordinal lintas paper | **Abalone** dengan binning yang dipatok | Banyak dipakai sebagai varian target *Rings* yang dipetakan ke kelas ordinal. Catat batas bin, pembuangan baris dan jumlah kelas; satu nama bisa berarti tugas berbeda. [UCI Abalone](https://archive.ics.uci.edu/dataset/1/abalone) · [Bukti ordinal](BUKTI_SSL_ORDINAL.md) |
| Pertahankan acuan regresi | **Superconductivity** | Target suhu kritis, 21.263 baris dan 81 fitur. Sudah punya hasil proyek serta rujukan benchmark supervised TabArena. [UCI](https://archive.ics.uci.edu/dataset/464/superconductivty+data) · [TabArena, Tabel 3](https://papers.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf#page=40) |
| Tambah regresi yang bisa disejajarkan dengan SSL | **Elevators versi SSDKL**, lalu **Combined Cycle Power Plant** | Elevators menjembatani SSDKL dan DiCoM. Combined Cycle Power Plant punya bukti CoGameReg sebagai Folds5x2_pp, target daya listrik. Untuk reproduksi utuh, gunakan file dan split yang dipakai paper. [Repositori resmi SSDKL](https://github.com/ermongroup/ssdkl) · [DiCoM §4.1](https://link.springer.com/content/pdf/10.1007/s10994-023-06305-0.pdf#page=9) · [CoGameReg §4.1](https://arxiv.org/html/2610.12884v1#S4.SS1) · [UCI Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant) |

**Jika menambah satu dataset per tugas terlebih dahulu, pilih Wine Quality Red dan Elevators versi SSDKL.** Wine memberi target ordinal asli lintas domain, dan Elevators memberi jalur pembanding SSL regresi dengan dua paper. Abalone lebih cocok jika tujuan khususnya menyamai eksperimen ordinal hasil binning.

CSV ordinal tahap 3 yang ada di workspace cocok dengan dimensi di atas: NHANES 5.223 × 30, LEV 1.000 × 4, Melbourne Airbnb 20.036 × 48, masing-masing dengan kolom target tambahan bernama `y`. Ini pemeriksaan dimensi dan nama kolom, bukan kesamaan split. [CSV NHANES](../../3-pembanding-ssl/dataset/oc05_nhanes.csv) · [CSV Melbourne](../../3-pembanding-ssl/dataset/oc10_melbourneAirbnb.csv)

## Cara membaca frekuensi pemakaian

- **Ordinal:** nama yang berulang antara lain **Abalone, California Housing, Census, dan Bank**. Banyak kemunculan memakai target numerik lalu dibagi menjadi kelas ordinal. Ketiganya muncul pada **5 dari 7** paper ordinal yang diaudit, termasuk TOR yang transduktif. **Wine Quality dan Car Evaluation** masing-masing muncul pada **3 dari 7** dan memberi opsi ordinal yang lebih mudah dihubungkan ke makna label. [Matriks per paper dan aturan hitung](BUKTI_SSL_ORDINAL.md)
- **Regresi:** **Elevators dan Parkinsons** berulang di SSDKL, DiCoM, dan CoGameReg. SSDKL dan DiCoM memakai suite yang sama. CoGameReg melaporkan versi Elevators dengan ukuran dan fitur berbeda, serta target Parkinsons yang berbeda dari eksperimen klasik. Dalam tujuh paper regresi yang diperiksa, Elevators, Parkinsons, Abalone, Space_ga, Kin8nm, dan Puma8NH masing-masing muncul tiga kali. Untuk replikasi, pilih versi dataset dari sumber eksperimen yang dituju. SkillCraft menarik sebagai penghubung: DiCoM mencatat tujuh tingkat skill berurutan, tetapi benchmark asal memakai skor regresi. [Bukti regresi dan versi dataset](BUKTI_SSL_REGRESI.md)
- Angka kemunculan di lampiran dihitung dari korpus yang bisa diperiksa pada audit ini. Satu paper dihitung sekali per keluarga nama. Korpus ini tidak dirancang untuk menyimpulkan dataset yang paling sering dipakai di seluruh literatur.

## Paper pembanding dan batas pemakaiannya

| Paper atau suite | Bisa dipakai untuk |
|---|---|
| [RankUp, NeurIPS 2024 §4](https://arxiv.org/html/2410.22124v1) dan [SSR-RCUS, AAAI 2026 Tabel 1–4](https://ojs.aaai.org/index.php/AAAI/article/download/39487/43448) | Referensi metode ranking dengan UTKFace, Yelp Review dan BVCC. Ketiganya berdomain gambar, teks, dan audio. |
| [Chen, AINIT 2025, Experimental Settings/Tabel I](https://doi.org/10.1109/ainit65432.2025.11035003) | Referensi ARC pada ordinal semi-supervised. Evaluasi gambar Adience dan OIA-DDR. |
| [Spectral seriation, §IV](https://arxiv.org/html/2512.09267) | Pembanding pseudo-ranking pada MRI, foto usia, audio dan data sintetis. |
| [TOC-UCO §3–5](https://arxiv.org/html/2507.17348v2) | Kurasi 46 dataset ordinal, sumber dan preprocessing, dengan 30 partisi train/test yang disediakan. Cocok untuk mengambil dataset dan split sumber; evaluasi SSL perlu menambahkan label mask di train. |
| [OpenML-CTR23](https://openreview.net/pdf?id=HebAOoMm94) dan [TabArena, Tabel 3](https://papers.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf#page=40) | Seleksi sumber data serta konteks benchmark regresi supervised. Membuat protokol SSL membutuhkan pemisahan label train dan penyamaan baseline. |
| [SSLAE, Machine Learning 2025 §4.1](https://link.springer.com/article/10.1007/s10994-025-06898-8) | Pembanding desain evaluasi SSL tabular. Paper menguji klasifikasi, jadi 90 dataset-nya tidak masuk hitungan benchmark regresi. |

## Protokol yang disarankan untuk TabPFN RankUp

1. **Pertahankan dua jalur evaluasi jika mengejar pembanding paper.** Jalur proyek memakai 1%, 10%, dan 30% label untuk kontinuitas. Jalur replikasi memakai split, budget dan metrik berdasarkan paper. Untuk ordinal klasik, Tsuchiya memakai 30 label. Untuk regresi, 100 dan 300 label menghubungkan SSDKL dan DiCoM. CoGameReg memakai 50, 100 dan 200 label dari pool 2.000. [Tsuchiya §6](https://arxiv.org/html/1901.11351v2#S6) · [SSDKL §4.2](https://proceedings.neurips.cc/paper_files/paper/2018/file/9d28de8ff9bb6a3fa41fddfdc28f3bc1-Paper.pdf#page=6) · [DiCoM §4.1](https://link.springer.com/content/pdf/10.1007/s10994-023-06305-0.pdf#page=9) · [CoGameReg §4.1](https://arxiv.org/html/2610.12884v1#S4.SS1)
2. **Buat split sebelum menyembunyikan label.** Ambil data tanpa label hanya dari bagian train. Di protokol induktif, validasi dan test berada di luar konteks fit dan pool SSL. Catat ID split, seed pemilihan label dan seed optimisasi secara terpisah. Jalankan pilot tiga mask lalu targetkan 5–10 mask untuk perbandingan utama jika anggaran cukup. Jumlah mask ini usulan proyek, mengikuti praktik pengulangan pada sumber. [DiCoM §4.1](https://link.springer.com/content/pdf/10.1007/s10994-023-06305-0.pdf#page=9)
3. **Hitung biaya label validasi.** Laporkan jumlah label train, label validasi dan label per kelas ordinal. Jika budget 30 label terlalu kecil, laporkan strategi stratifikasi dan anggaran minimum secara eksplisit. Pilih checkpoint dan cut point ordinal dengan label validasi atau kalibrasi. Bekukan sebelum test. Untuk dataset versi binned, tetapkan batas dari paper atau fit batas kustom pada train sesuai protokol.
4. **Samakan data dan kontrol.** Untuk setiap mask, jalankan TabPFN langsung, student supervised, student distilasi, student RankUp, serta RankUp + distilasi. Tambah rotasi setelah efek RankUp bisa dibaca. Gunakan split dan mask yang sama untuk semua varian serta catat apakah fitting preprocessing mendapat akses ke fitur train tanpa label.
5. **Laporkan metrik dan perbedaan per mask.** Ordinal memakai QWK dan ordinal MAE (serta jumlah label per tingkat); regresi memakai MSE dalam unit target asli dan tambahkan RMSE/MAE, plus Spearman untuk melihat kualitas urutan. Laporkan rerata, simpangan baku, selisih berpasangan, dan proporsi pseudo-rank yang lolos confidence. Jika raw data punya grup, waktu, atau duplikat, periksa pemisahan antarsplit sesuai penggunaan yang ingin diuji.

## Bukti dan arsip

- [Bukti ordinal per paper](BUKTI_SSL_ORDINAL.md)
- [Bukti regresi per paper](BUKTI_SSL_REGRESI.md)
- [Indeks PDF dan sumber resmi](../paper/README.md)
- [Run lokal Tahap 8 dan audit split awal](../../8-tabpfn-ssl/dokumen/RISET_DATASET_SSL_TABULAR.md)
