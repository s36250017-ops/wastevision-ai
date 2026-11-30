# Deployment ke Streamlit Community Cloud
> Langkah ini belum dicoba untuk proyek ini. Uji setelah `best.pt` tersedia.

## 1. Uji lokal dulu (Python 3.11 atau 3.12 disarankan)
    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate        # macOS/Linux
    pip install -r requirements.txt
    streamlit run app.py
Buka http://localhost:8501. Kamera berfungsi di `localhost` atau HTTPS.

## 2. Unggah ke GitHub
Ekstrak `wastevision_model.zip` di folder proyek, lalu:

    git init
    git add .
    git commit -m "WasteVision AI"
    git branch -M main
    git remote add origin https://github.com/USERNAME/wastevision-ai.git
    git push -u origin main

Pastikan `models/best.pt` ikut terunggah (batas file GitHub 100 MB) dan `secrets.toml` **tidak** ikut.

## 3. Deploy
1. Buka https://share.streamlit.io dan masuk dengan GitHub.
2. **Create app**, pilih repositori, branch `main`, main file `app.py`.
3. Di **Advanced settings**, pilih Python 3.12 dan isi Secrets (bagian 4).
4. **Deploy**, lalu pantau log.

## 4. TURN server untuk kamera
Di cloud, STUN saja sering tidak cukup. Dokumentasi streamlit-webrtc menyatakan Community Cloud memerlukan TURN.
Versi 0.78+ mendukung Cloudflare Realtime TURN: <https://github.com/whitphx/streamlit-webrtc>.
Buat TURN key di dashboard Cloudflare (periksa harga dan kuota terbaru), lalu isi Secrets:

    CLOUDFLARE_TURN_KEY_ID = "..."
    CLOUDFLARE_TURN_KEY_API_TOKEN = "..."

Penyedia lain bisa memakai bagian `[turn]` (lihat `.streamlit/secrets.toml.example`). Kredensial statis ini
**terlihat di browser pengunjung**, jadi gunakan akun dengan batas kuota.
Pada aplikasi publik, pengunjung ikut memakai kuota TURN Anda.

## 5. Masalah umum
| Gejala | Yang dicoba |
|---|---|
| `libGL.so.1` tidak ditemukan | Pastikan `packages.txt` ada di root repositori |
| Log gagal pada paket `libglib2.0-0` | Ganti baris itu dengan `libglib2.0-0t64` |
| Instalasi dependensi gagal atau salah versi | Indeks tambahan PyTorch bisa membuat installer mengambil paket lain dari indeks itu. Baca nama paket di log, lalu kunci versinya |
| Instalasi terlalu besar atau memori habis | Pastikan torch versi `+cpu` terpasang; gunakan `yolo26n`; kecilkan video |
| `best.pt` gagal dimuat | Samakan versi `ultralytics` dan `torch` dengan `metrics.json` |
| Kamera hitam atau terus "connecting" | Cek izin kamera, konfigurasi TURN, dan coba jaringan lain |

## 6. Pengujian setelah online
- [ ] Semua halaman terbuka di laptop dan ponsel
- [ ] JPG, JPEG, PNG (termasuk foto vertikal dan PNG transparan)
- [ ] Gambar tanpa sampah: periksa apakah muncul kotak palsu
- [ ] Kamera: izinkan, tolak, mulai, hentikan; coba dari jaringan seluler
- [ ] Video pendek bisa diputar dan diunduh
- [ ] Angka Dashboard sesuai dengan aktivitas
- [ ] Dua pengguna bersamaan

## Catatan
- SQLite di Community Cloud **tidak permanen**: statistik bisa hilang saat aplikasi di-reboot atau di-deploy ulang.
  Untuk statistik permanen, ganti `wastevision/stats.py` ke database eksternal.
- "Semua pengguna" menampilkan angka agregat dan waktu aktivitas kepada semua pengunjung. Gambar tidak disimpan.
- Ultralytics berlisensi **AGPL-3.0** (atau lisensi Enterprise). Untuk aplikasi publik dengan opsi AGPL,
  sediakan kode sumber terbuka dengan lisensi yang sesuai: <https://www.ultralytics.com/license>.
