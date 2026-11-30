# Tahap 1: Pemilihan Dataset (diperiksa 29 November 2026)

## Cara pemeriksaan
Dataset **belum diunduh** saat dokumen ini dibuat. Halaman Kaggle tidak bisa dibuka langsung (hanya metadata),
sehingga fakta di bawah berasal dari teks halaman yang terindeks mesin pencari, halaman Roboflow, kartu dataset
Hugging Face, dan laporan proyek lain. Notebook memverifikasinya ulang pada file asli.

## Pilihan utama
**Garbage Detection – 6 Waste Categories** (viswaprakash1990)
<https://www.kaggle.com/datasets/viswaprakash1990/garbage-detection>

| Pemeriksaan | Temuan |
|---|---|
| Jumlah gambar | 10.464 |
| Split bawaan | train 7.324 / valid 2.098 / test 1.042 |
| Kelas (6) | BIODEGRADABLE, CARDBOARD, GLASS, METAL, PAPER, PLASTIC |
| Format | YOLO (.txt), folder `train|valid|test/images|labels`, `data.yaml` |
| Lisensi | CC BY 4.0 (wajib atribusi) |
| Sumber asal | Roboflow *GARBAGE CLASSIFICATION 3* oleh Material Identification, CC BY 4.0: <https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2> |

## Kekurangan (penting)
1. **Split bawaan diduga rusak.** Proyek [WasteSense](https://github.com/Shreyansh303/WasteSense) melaporkan valid
   tidak berisi paper/plastic, dan test tidak berisi glass/biodegradable/cardboard. Laporan lain
   ([gabrielmazino](https://github.com/gabrielmazino/yolov8-waste-detection)) menunjukkan angka validation yang sangat
   timpang: biodegradable 13.637 kotak, paper hanya 33, plastic 214. Angka ini tidak sepenuhnya sama dengan klaim pertama,
   jadi **periksa tabel pada bagian 6 notebook**. Pipeline ini selalu membuat split ulang.
2. **Ketidakseimbangan kelas.** Sebuah repositori dengan 10.447 gambar berkelas sama
   ([lonlonago](https://github.com/lonlonago/Object-Detection-Garbage-Classification-Dataset-10447-images-Pcs-6-classYOLO-VOC-format))
   mencatat biodegradable 43.932 dari 72.574 kotak (sekitar 61%). Itu kemungkinan kemasan lain dari data serupa,
   bukan bukti angka pasti dataset ini.
3. **Preprocessing sebelumnya.** Ekspor Roboflow versi 2 mencantumkan resize *stretch* 416×416 dan flip horizontal acak.
4. **Domain.** Hasil pada test dari sumber yang sama belum tentu berlaku untuk foto atau webcam Anda. WasteSense
   melaporkan penurunan besar pada foto dunia nyata dengan model mereka.
5. **Definisi "Biodegradable" tidak dijelaskan secara tertulis** pada sumber yang saya temukan. Karena itu pemetaan
   ke *Organic* memerlukan audit visual (bagian 7 notebook). Kertas dan kardus tetap kelas terpisah.

## Alternatif
| Dataset | Catatan |
|---|---|
| Roboflow GARBAGE CLASSIFICATION 3 (sumber asli) | Bukan Kaggle. Versi 1 (17.365 gambar; train 14.225) memiliki train lebih besar, kemungkinan karena augmentasi |
| [Waste Classification YOLOv8](https://www.kaggle.com/datasets/spellsharp/garbage-data) | Berlisensi MIT di Kaggle, 44 kelas menurut `data.yaml`; `data.yaml` juga menyebut proyek Roboflow CC BY 4.0. Perlu pemetaan yang cermat |
| [Garbage Classification](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification) | **Tidak cocok**: klasifikasi gambar, tanpa Organic |

Jika audit gagal (label banyak salah atau Biodegradable tidak sesuai), jangan lanjutkan training. Pertimbangkan
alternatif atau tambahkan foto yang Anda anotasi sendiri. Foto tambahan untuk train jangan diambil dari test.

## Atribusi yang disarankan
> Dataset: "Garbage Detection – 6 Waste Categories" (Viswa Prakash, Kaggle), berasal dari "GARBAGE CLASSIFICATION 3"
> (Material Identification, Roboflow Universe). Lisensi CC BY 4.0. Perubahan: validasi label, penghapusan duplikat
> identik, split ulang, dan penamaan Biodegradable menjadi Organic.
