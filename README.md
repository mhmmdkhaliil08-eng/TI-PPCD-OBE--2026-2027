# Sistem Kehadiran Berbasis Wajah (HOG + SVM)

Aplikasi web untuk pencatatan kehadiran berbasis pengenalan wajah menggunakan **OpenCV (Haar Cascade + CLAHE)**, **HOG (Histogram of Oriented Gradients)**, dan **SVM** dengan backend **FastAPI**.

## Struktur Proyek

- `app.py` — Backend FastAPI, streaming kamera MJPEG, API absensi, pengelolaan dataset, dan training ulang model.
- `templates/index.html` & `static/style.css` — Antarmuka dashboard web.
- `absensi.py`, `dataset.py`, `train_model.py` — Skrip CLI awal untuk pengambilan dataset, training, dan absensi.
- `model_hog_svm.pkl` — Model terlatih.
- `absensi.csv` — Log data kehadiran (`Nama,Tanggal,Jam`).
- `requirements.txt` — Daftar library Python yang digunakan (mengunci `opencv-python==4.14.0.94` agar `<5`).

## Cara Menjalankan di Komputer Lokal

1. **Clone repositori:**
   ```bash
   git clone https://github.com/mhmmdkhaliil08-eng/TI-PPCD-OBE--2026-2027.git
   cd TI-PPCD-OBE--2026-2027
   ```

2. **Buat dan aktifkan virtual environment (`venv`) dengan Python 3.12:**
   - Windows (PowerShell):
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - Linux / macOS:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan server web:**
   ```bash
   uvicorn app:app --reload
   ```
   Lalu buka `http://127.0.0.1:8000` di browser.
