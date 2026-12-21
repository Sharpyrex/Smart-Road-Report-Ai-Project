# Smart Road Report (prototipe)

Warga mengunggah foto jalan rusak. Model YOLOv8 (hasil training RDD2022) mendeteksi kerusakan,
sistem menghitung skor keparahan, menggabungkan laporan di titik yang sama, lalu menyusun daftar
prioritas perbaikan di dashboard petugas.

## Menjalankan
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# pastikan models/best.pt ada (hasil training)
export ADMIN_PASSWORD=ganti-ini                        # Windows: set ADMIN_PASSWORD=ganti-ini
.\.venv\Scripts\Activate.ps1
$env:MODEL_PATH="models\best_indonesia.pt"
python app.py
```
- Warga: http://localhost:5000
- Petugas: http://localhost:5000/admin (username bebas, password = `ADMIN_PASSWORD`, default `admin`)

Peta memakai Leaflet + OpenStreetMap, jadi butuh internet saat membuka halaman.
Model Pertama - best.pt
Model Kedua - best_indonesia.pt

## Alur
1. Foto diunggah -> lokasi dibaca dari EXIF GPS foto; jika tidak ada, dari titik yang diklik di peta.
2. `detector.py`: YOLO mendeteksi D00 (retak memanjang), D10 (retak melintang), D20 (retak buaya), D40 (lubang).
3. `scoring.py`: skor per deteksi = bobot kelas x confidence x (1 + faktor ukuran); dijumlah per foto -> Ringan / Sedang / Berat.
4. Penggabungan: laporan dalam radius `MERGE_RADIUS_M` (default 30 m) dari titik yang belum "Selesai" digabung ke titik itu.
5. Prioritas = skor tertinggi x (1 + 0,25 per laporan tambahan, maks. 8 tambahan).
6. Petugas mengubah status: Baru -> Diverifikasi -> Dijadwalkan -> Dikerjakan -> Selesai. Warga memantau lewat kode `JL-XXXXXX`.

## Pengaturan (environment variable)
| Nama | Default | Fungsi |
|---|---|---|
| `MODEL_PATH` | `models/best_indonesia.pt` | lokasi model |
| `CONF` | `0.25` | ambang confidence deteksi |
| `MERGE_RADIUS_M` | `30` | radius penggabungan laporan (meter) |
| `ADMIN_PASSWORD` | `admin` | password dashboard petugas (WAJIB diganti) |
| `PORT` | `5000` | port server |

## Yang perlu dikalibrasi / dikembangkan
- Bobot kelas dan ambang Ringan/Sedang/Berat di `scoring.py` adalah heuristik awal. Samakan dengan standar Dinas PU (mis. nilai PCI/SDI).
- Model dilatih dari foto luar Indonesia (RDD2022), jadi tambahkan 100-300 foto jalan lokal untuk fine-tuning.
- Untuk produksi: ganti login Basic dengan akun petugas, pakai PostgreSQL, dan jalankan lewat gunicorn di belakang HTTPS.
- Tes tanpa model: `MOCK_DETECTOR=1 python app.py` memakai deteksi acak (hanya untuk uji alur, bukan hasil nyata).


## Fitur dashboard tambahan
- `/admin/laporan` : tabel semua laporan warga + filter (tiket, tingkat, jenis, status, sumber GPS, tanggal); `/admin/laporan.csv` mengunduh hasil filter.
- `/admin` : grafik ringkasan (per tingkat, jenis kerusakan, status, laporan per hari).
- `/admin/cetak` : laporan cetak / simpan PDF.
- `python tes_gps.py folder_foto` : uji pembacaan GPS EXIF dan jarak antar foto.
