# ♻️ WasteVision AI — Smart Waste Detection System

Aplikasi web untuk mendeteksi enam jenis sampah pada gambar, kamera, dan video menggunakan Ultralytics YOLO
dan Streamlit.

**URL aplikasi:** https://wastevision-ai-ubm.streamlit.app/

**Kode sumber:** https://github.com/s36250017-ops/wastevision-ai

## Fitur
| Halaman | Isi |
|---|---|
| Home | Penjelasan, tujuan, teknologi, dan ringkasan fitur |
| Dashboard | Statistik dari penggunaan aplikasi |
| Image Prediction | Upload JPG/JPEG/PNG (maks. 10 MB, 50 megapiksel), bounding box, confidence, tabel hasil |
| Real-Time Detection | Deteksi dari webcam lewat browser (streamlit-webrtc) |
| Video Detection | Upload MP4/MOV/AVI (maks. 50 MB, 60 detik pertama diproses), lihat dan unduh hasil |
| Model Insight | Informasi model, dataset, metrik, confusion matrix, grafik training, keterbatasan |

## Kelas
| ID | Kelas | Arti |
|---|---|---|
| 0 | Organic | Organik |
| 1 | Cardboard | Kardus |
| 2 | Glass | Kaca |
| 3 | Metal | Logam |
| 4 | Paper | Kertas |
| 5 | Plastic | Plastik |

Urutan ID mengikuti dataset sumber. Aplikasi menolak model yang urutan kelasnya berbeda.

## Dataset dan atribusi
[Garbage Detection – 6 Waste Categories](https://www.kaggle.com/datasets/viswaprakash1990/garbage-detection)
(Viswa Prakash, Kaggle), berasal dari
[GARBAGE CLASSIFICATION 3](https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2)
(Material Identification, Roboflow Universe). Lisensi yang tercantum:
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Perubahan: validasi label, penghapusan file identik, split ulang berbasis grup, dan penamaan kelas
Biodegradable menjadi Organic.

| Train | Validation | Test |
|---|---|---|
| 7.289 gambar | 2.105 gambar | 1.053 gambar |

## Model dan evaluasi
YOLO26s dengan transfer learning, `imgsz` 640, dilatih di Google Colab (GPU Tesla T4), Ultralytics 8.4.222.
Konfigurasi lengkap ada di `models/reports/args.yaml`.

Hasil pada 1.053 gambar test:

| Kelas | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| **Semua** | **0,779** | **0,554** | **0,637** | **0,453** |
| Organic | 0,774 | 0,528 | 0,611 | 0,352 |
| Cardboard | 0,724 | 0,530 | 0,599 | 0,444 |
| Glass | 0,885 | 0,598 | 0,696 | 0,512 |
| Metal | 0,825 | 0,659 | 0,738 | 0,545 |
| Paper | 0,757 | 0,528 | 0,594 | 0,466 |
| Plastic | 0,706 | 0,483 | 0,582 | 0,398 |

## Keterbatasan
- Objek bisa terlewat, salah kelas, atau muncul kotak palsu. Contoh dari uji manual: kertas remas pada gambar
  kolase dikenali sebagai Plastic, dan barang rumah tangga pada video diduga salah dikenali sebagai Metal dan Organic.
- Satu benda bisa mendapat lebih dari satu kotak.
- Benda di luar enam kelas dapat dipaksa masuk ke salah satu kelas.
- Hasil data test belum tentu sama dengan hasil pada kondisi nyata.
- Jumlah objek video adalah total nilai puncak per kelas, bukan jumlah benda unik.
- Hasil aplikasi tidak boleh menjadi satu-satunya dasar pemilahan sampah.

## Menjalankan secara lokal (Windows, Python 3.12)
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

Buka http://localhost:8501. Model harus ada di `models/best.pt`.
Versi PyTorch berakhiran `+cpu` ditujukan untuk Windows dan Linux. Di macOS, hapus akhiran tersebut.

## Training ulang
Jalankan `notebooks/WasteVision_Training.ipynb` di Google Colab dari atas. Notebook berisi EDA, audit kelas
Biodegradable, preprocessing, training, evaluasi, dan ekspor model. Jika mengubah `training/*.py`, jalankan
`python training/make_notebook.py`.

## Struktur proyek
    app.py          titik masuk dan navigasi
    views/          satu file per halaman
    wastevision/    konfigurasi, pemuatan model, gambar kotak, video, statistik, tampilan
    training/       EDA, preprocessing, pembuat notebook
    notebooks/      notebook Google Colab
    models/         best.pt, metrics.json, reports/
    tests/          pengujian otomatis (pytest)
    docs/           pemilihan dataset dan panduan deployment

Folder `views/` dipakai sebagai pengganti `pages/` agar Streamlit tidak membuat menu otomatis tambahan.
Logo berupa SVG di `wastevision/ui.py`.

## Privasi
Aplikasi tidak menyimpan gambar, video, atau frame kamera secara permanen. File diproses di server
(video memakai folder sementara). Yang dicatat untuk Dashboard hanya waktu, ID sesi acak, jenis input,
dan jumlah deteksi. Di Streamlit Community Cloud, catatan ini tidak dijamin tersimpan permanen.

## Deployment
Lihat `docs/DEPLOYMENT.md`.

## Lisensi
Kode proyek dan model hasil training dibagikan di bawah **AGPL-3.0** (lihat file `LICENSE`), mengikuti
[ketentuan Ultralytics](https://www.ultralytics.com/license). Pilihan lain adalah lisensi Ultralytics Enterprise.
Dataset tetap mengikuti CC BY 4.0.

| Komponen | Lisensi |
|---|---|
| Ultralytics YOLO | AGPL-3.0 |
| Streamlit | Apache-2.0 |
| streamlit-webrtc | MIT |
| PyTorch | Gabungan lisensi permisif, antara lain Apache-2.0, BSD-2-Clause, BSD-3-Clause, dan MIT |
| torchvision | BSD |
| OpenCV (opencv-python) | Apache-2.0 |
| PyAV | BSD-3-Clause |
| Altair | BSD |
| NumPy | BSD-3-Clause dan lisensi permisif lain |
| pandas | BSD-3-Clause |
| Pillow | MIT-CMU |
| PyYAML | MIT |

Paket biner (misalnya PyAV dan OpenCV) dapat menyertakan pustaka lain seperti FFmpeg dengan lisensinya sendiri.
Tabel ini hanya memuat komponen utama, bukan semua dependensi turunan.
