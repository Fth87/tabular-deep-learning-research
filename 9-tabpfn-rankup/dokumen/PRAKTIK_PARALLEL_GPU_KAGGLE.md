# Praktik paralel GPU Kaggle untuk Tahap 9

## Temuan dokumentasi

- Notebook Kaggle dengan akselerator **T4 x2** menyediakan dua GPU T4, 4 CPU core, RAM 29 GB, dan batas eksekusi 12 jam per sesi. Seluruh notebook harus selesai dalam batas sesi untuk `Save & Run All`. [Kaggle Notebooks: spesifikasi](https://www.kaggle.com/docs/notebooks)
- Optuna `Study.optimize(n_jobs=...)` menjalankan trial dengan **thread**. FAQ Optuna menyebut pendekatan ini bisa dibatasi GIL; dokumentasi merekomendasikan pemrosesan berbasis proses bila pekerjaan CPU-bound. Untuk beberapa proses pada satu mesin, dokumentasi memberi contoh `JournalStorage` atau RDB. [Optuna: parallel optimization](https://optuna.readthedocs.io/en/stable/faq.html) · [Optuna: parallelization guide](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/004_distributed.html)
- Optuna **tidak merekomendasikan SQLite untuk optimasi paralel** karena masalah konkurensi dan `database is locked`. SQLite cocok untuk alur serial yang sekarang, tetapi backend studi perlu diganti sebelum worker proses berbagi satu studi. [Optuna FAQ: SQLite dan paralelisme](https://optuna.readthedocs.io/en/stable/faq.html#how-can-i-solve-the-error-that-occurs-when-performing-parallel-optimization-with-sqlite3)
- PyTorch menyarankan `CUDA_VISIBLE_DEVICES` untuk membatasi GPU yang terlihat; tensor yang dialokasikan pada perangkat `cuda` mengikuti perangkat CUDA aktif. Dalam worker yang hanya melihat satu GPU, GPU tersebut dapat diakses sebagai `cuda:0`. [PyTorch: CUDA environment variables](https://docs.pytorch.org/docs/stable/cuda_environment_variables.html) · [PyTorch: CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- PyTorch menyarankan DDP dibanding `DataParallel` untuk *satu training job* yang membagi batch dan menyinkronkan gradien antar-GPU. Untuk eksperimen ini, tiap trial adalah training job terpisah dan model muat pada satu GPU; dua trial independen, masing-masing satu GPU, menghindari komunikasi gradien dan lebih sesuai daripada DDP. [PyTorch: DDP](https://docs.pytorch.org/docs/stable/notes/ddp.html) · [PyTorch: distributed overview](https://docs.pytorch.org/tutorials/beginner/dist_overview.html)

## Implikasi untuk notebook ini

Runner saat ini tidak memakai dua T4 secara paralel: satu `device="cuda"` dipakai untuk model, dan `study.optimize()` tidak diberi opsi paralel sehingga default-nya satu trial pada satu waktu. Mengaktifkan T4 x2 di Kaggle saja tidak mengubah perilaku itu.

Desain yang disarankan:

1. **Optuna trial-level parallelism:** maksimal dua proses worker, satu per T4, dengan `CUDA_VISIBLE_DEVICES` disetel sebelum proses mengimpor PyTorch. Worker mengambil trial dari satu studi Optuna berbasis `JournalStorage` (atau RDB), bukan SQLite. Jalankan paling banyak dua proses karena sesi hanya memiliki dua GPU dan empat CPU core.
2. **Tidak memakai DDP untuk tuning:** jangan membagi satu trial ke dua GPU. Setiap trial punya state, seed, model, optimizer, EMA, dan validasi sendiri; antar-trial tidak ada gradien yang perlu disinkronkan.
3. **Evaluasi akhir:** pekerjaan `(dataset, fraksi label, seed)` independen dan bisa dijadwalkan dua sekaligus dengan pembatasan GPU yang sama. Hindari dua proses mengerjakan folder output yang sama; tiap run sudah memiliki direktori unik.
4. **Batas waktu:** default baseline mencakup 20 trial × 512 langkah per dataset dan 18 run evaluasi per dataset. Empat dataset berarti 80 trial tuning dan 72 run evaluasi, sehingga berisiko melampaui satu sesi. Dua GPU dapat mengurangi waktu dinding, bukan jumlah komputasi. Dari log Kaggle saat tuning 50 trial, satu dataset memerlukan sekitar 3,3–3,6 jam; tuning 20 trial diperkirakan sekitar 1,3–1,5 jam. Durasi 18 run evaluasi per dataset belum terukur; batasi `DATASETS` per sesi bila diperlukan.
5. **Checkpointing/resume:** simpan state Optuna setelah tiap trial di storage persisten dan ekspor trial CSV serta konfigurasi terbaik. `/kaggle/working` bertahan selama sesi, tetapi hasil perlu diunduh/diunggah sebagai output Kaggle sebelum memulai sesi baru. Jangan mengandalkan database SQLite untuk dua worker.

## Keputusan implementasi

Runner memakai maksimal **dua worker proses**, masing-masing diluncurkan dengan `CUDA_VISIBLE_DEVICES` untuk satu T4; dalam worker, GPU yang terlihat menjadi `cuda:0`. Trial satu dataset dibagi ke dua worker dan berbagi `JournalStorage`. Evaluasi akhir membagi tuple dataset/fraksi/seed yang folder outputnya independen ke dua worker. Pada konfigurasi satu GPU, runner turun otomatis ke satu worker.

Sampler TPE memakai seed terpisah per worker dan 10 startup trial sebelum memodelkan ruang pencarian. Karena trial paralel selesai dalam urutan yang bergantung pada kecepatan worker, urutan proposal TPE dan hasil tuning tidak dijamin identik antar-run; konfigurasi, seed sampler, riwayat trial dan nilai terbaik disimpan. Untuk reproduksi proposal deterministik, jalankan `PARALLEL_GPUS = 1`.

Ini menghilangkan idle GPU dan bisa mengurangi waktu dinding, tetapi bukan jaminan seluruh 272 run selesai di bawah batas sesi Kaggle. Patokan durasi harus diambil dari satu trial dan satu run akhir di Kaggle; artefak hasil perlu disimpan sebelum sesi berakhir. Training tidak dijalankan lokal.
