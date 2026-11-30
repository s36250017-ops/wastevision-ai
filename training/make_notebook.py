"""Membangun notebook Colab dari skrip di folder ini (agar kodenya selalu sama)."""
import json
from pathlib import Path

HERE = Path(__file__).parent
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n").splitlines(True)})


md("""
# WasteVision AI: Notebook Training (Google Colab)
Jalankan cell **berurutan dari atas**. Sebelum mulai: **Runtime > Change runtime type > T4 GPU**.

Notebook berhenti satu kali di **bagian 7** untuk pemeriksaan manual kelas *Biodegradable*.
""")
md("## 1. Cek GPU")
code("""
!nvidia-smi
import torch
assert torch.cuda.is_available(), "GPU belum aktif: Runtime > Change runtime type > T4 GPU"
print("GPU:", torch.cuda.get_device_name(0), "| PyTorch:", torch.__version__)
""")
md("## 2. Instalasi")
code("""
!pip install -q "ultralytics>=8.4" kagglehub
import ultralytics
ultralytics.checks()
""")
md("## 3. Google Drive (hasil training tetap ada jika sesi Colab terputus)")
code("""
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
PROJECT = Path('/content/drive/MyDrive/WasteVision'); PROJECT.mkdir(parents=True, exist_ok=True)
""")
md("## 4. Tulis skrip pipeline")
for name in ["dataset_utils.py", "eda.py", "prepare_dataset.py"]:
    code(f"%%writefile /content/{name}\n" + (HERE / name).read_text(encoding="utf-8"))
code("import sys; sys.path.insert(0, '/content')")
md("""
## 5. Unduh dataset dari Kaggle
Dataset: <https://www.kaggle.com/datasets/viswaprakash1990/garbage-detection>.
**Buka halaman tersebut dan pastikan lisensinya masih CC BY 4.0.** Jika diminta login, jalankan `kagglehub.login()`
dan masukkan API token dari akun Kaggle Anda (jangan simpan token di GitHub).
""")
code("""
import kagglehub
from dataset_utils import find_root, check_source_names, scan
RAW = find_root(Path(kagglehub.dataset_download('viswaprakash1990/garbage-detection')))
print(RAW); print("Urutan kelas:", check_source_names(RAW))
""")
md("## 6. EDA pada split **asli**")
code("""
import eda
records = scan(RAW)
EDA_DIR = PROJECT / 'reports' / 'eda'
eda.run(records, EDA_DIR)
""")
code("""
from IPython.display import Image, display
for f in ['class_distribution.png', 'quality_and_boxes.png', 'samples_with_boxes.png']:
    display(Image(filename=str(EDA_DIR / f)))
""")
md("""
## 7. Audit manual kelas Biodegradable
Periksa 40 potongan gambar di bawah. Ubah menjadi `True` **hanya jika** isinya memang sampah organik
(sisa makanan, buah, sayur, daun, dan sejenisnya). Jika banyak berisi kertas, kardus, atau benda lain,
jangan lanjutkan; nama kelas "Organic" akan menyesatkan.
Periksa juga `audit_<kelas>.png` lain untuk melihat label yang salah.
""")
code("""
display(Image(filename=str(EDA_DIR / 'audit_biodegradable.png')))
""")
code("""
ORGANIC_MAPPING_VERIFIED = False  # <- ubah menjadi True setelah diperiksa
assert ORGANIC_MAPPING_VERIFIED, "Audit kelas Biodegradable belum dikonfirmasi."
""")
md("""
## 8. Preprocessing dan split ulang (bebas leakage)
- Gambar dengan label hilang, kosong, atau rusak dikeluarkan dan dicatat di `excluded.csv`.
- Foto asli yang sama (nama sumber Roboflow, file identik, atau dHash mirip) selalu berada pada split yang sama.
- Resize **tidak** ditulis ke file. Ultralytics melakukan *letterbox* ke `imgsz` saat training sehingga anotasi tetap konsisten.
""")
code("""
import shutil, prepare_dataset
DATA = Path('/content/dataset')
if DATA.exists(): shutil.rmtree(DATA)
report = prepare_dataset.prepare(records, DATA, seed=42, threshold=4)
for f in ['data.yaml', 'split_manifest.csv', 'excluded.csv', 'prepare_report.json']:
    shutil.copy2(DATA / f, PROJECT / 'reports' / f)
""")
code("""
import pandas as pd
display(pd.DataFrame(report['objects_per_split']))
""")
md("""
## 9. Training (transfer learning)
| Pengaturan | Nilai | Alasan |
|---|---|---|
| Model | `yolo26s.pt` (pretrained COCO) | Generasi Ultralytics terbaru; ukuran *small* sebagai kompromi akurasi dan kecepatan. Ganti ke `yolo26n.pt` jika kamera di server CPU terlalu lambat |
| epochs / patience | 100 / 20 | Berhenti otomatis jika tidak membaik selama 20 epoch |
| batch | 16 | Titik awal untuk T4; turunkan ke 8 jika *out of memory* |
| imgsz | 640 | Ukuran standar. Jika gambar sumber lebih kecil, pembesaran tidak menambah detail |
| optimizer | `auto` | Ultralytics memilih optimizer, learning rate, dan momentum. Pada mode ini `lr0` manual diabaikan; nilai terpakai tercetak di log |
| Augmentasi | bawaan + rotasi 10° | Hanya diterapkan pada data train saat training |

Sesi Colab gratis dapat terputus. Jalankan lagi semua cell dari atas; training dilanjutkan dari `last.pt` di Drive.
Untuk eksperimen baru dengan pengaturan lain, ganti `RUN_NAME` agar tidak melanjutkan run lama.
Split yang dihasilkan sama karena seed dan data sama.
""")
code("""
from ultralytics import YOLO
MODEL_NAME = 'yolo26s'
RUN_NAME = 'wastevision'
RUN = PROJECT / 'runs' / RUN_NAME
LAST = RUN / 'weights' / 'last.pt'
if LAST.exists():
    try:
        YOLO(str(LAST)).train(resume=True)
    except AssertionError as e:
        print("Tidak ada yang perlu dilanjutkan:", e)
else:
    YOLO(f'{MODEL_NAME}.pt').train(
        data=str(DATA / 'data.yaml'), epochs=100, patience=20, batch=16, imgsz=640,
        optimizer='auto', seed=42, deterministic=True, degrees=10.0, device=0,
        project=str(PROJECT / 'runs'), name=RUN_NAME, exist_ok=True, plots=True)
""")
md("## 10. Grafik loss, metrik validasi, dan confusion matrix")
code("""
for f in ['results.png', 'confusion_matrix.png', 'confusion_matrix_normalized.png']:
    if (RUN / f).exists(): display(Image(filename=str(RUN / f)))
print((RUN / 'args.yaml').read_text())
""")
md("""
## 11. Evaluasi final pada data **test**
Jalankan setelah semua keputusan (model, epoch, dan lainnya) selesai berdasarkan data validation.
Jangan menyetel ulang model berdasarkan angka test.
""")
code("""
import json, datetime, torch, ultralytics
best = YOLO(str(RUN / 'weights' / 'best.pt'))
m = best.val(data=str(DATA / 'data.yaml'), split='test', imgsz=640, plots=True,
             project=str(PROJECT / 'runs'), name='test_eval', exist_ok=True)
per_class = [{'class': best.names[int(c)], 'precision': float(m.box.p[i]), 'recall': float(m.box.r[i]),
              'mAP50': float(m.box.ap50[i]), 'mAP50_95': float(m.box.ap[i])}
             for i, c in enumerate(m.box.ap_class_index)]
metrics = {
    'split': 'test', 'model': MODEL_NAME, 'imgsz': 640,
    'evaluated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    'test_images': report['images_per_split']['test'],
    'versions': {'ultralytics': ultralytics.__version__, 'torch': torch.__version__},
    'gpu': torch.cuda.get_device_name(0),
    'overall': {'precision': float(m.box.mp), 'recall': float(m.box.mr),
                'mAP50': float(m.box.map50), 'mAP50_95': float(m.box.map)},
    'per_class': per_class,
}
display(pd.DataFrame(per_class)); print(json.dumps(metrics['overall'], indent=2))
TEST_DIR = Path(m.save_dir)
for f in ['confusion_matrix.png', 'confusion_matrix_normalized.png', 'BoxPR_curve.png', 'PR_curve.png']:
    if (TEST_DIR / f).exists(): display(Image(filename=str(TEST_DIR / f)))
""")
md("""
## 12. Uji gambar baru
Unggah foto **milik Anda sendiri** yang tidak berasal dari dataset. Catat objek yang terlewat, salah kelas,
dan kotak palsu pada latar belakang.
""")
code("""
from google.colab import files
NEW = Path('/content/new_images'); NEW.mkdir(exist_ok=True)
for name, content in files.upload().items():
    (NEW / name).write_bytes(content)
from PIL import Image as PILImage
for result in best.predict(source=str(NEW), conf=0.25, save=True,
                           project=str(PROJECT / 'runs'), name='new_images', exist_ok=True):
    preview = PILImage.fromarray(result.plot()[..., ::-1]); preview.thumbnail((800, 800)); display(preview)
""")
md("""
## 13. Ekspor paket untuk aplikasi
Ekstrak `wastevision_model.zip` di folder utama proyek. Isinya masuk ke folder `models/`.
""")
code("""
EXPORT = Path('/content/export/models'); shutil.rmtree(EXPORT.parent, ignore_errors=True)
(EXPORT / 'reports').mkdir(parents=True)
shutil.copy2(RUN / 'weights' / 'best.pt', EXPORT / 'best.pt')
(EXPORT / 'metrics.json').write_text(json.dumps(metrics, indent=2))
for src in [RUN / 'results.png', RUN / 'results.csv', RUN / 'args.yaml', TEST_DIR / 'confusion_matrix.png',
            TEST_DIR / 'confusion_matrix_normalized.png', PROJECT / 'reports' / 'prepare_report.json']:
    if src.exists(): shutil.copy2(src, EXPORT / 'reports' / src.name)
shutil.copy2(RUN / 'confusion_matrix.png', EXPORT / 'reports' / 'val_confusion_matrix.png')
shutil.make_archive('/content/wastevision_model', 'zip', EXPORT.parent)
shutil.copy2('/content/wastevision_model.zip', PROJECT)
files.download('/content/wastevision_model.zip')
""")

notebook = {"cells": cells, "metadata": {
    "accelerator": "GPU", "colab": {"provenance": []},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
target = HERE.parent / "notebooks" / "WasteVision_Training.ipynb"
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
print("Notebook:", target, "|", len(cells), "cell")
