# Prediksi Pendapatan Box Office Film (Berbasis Web)

Aplikasi web (Flask) yang memperkirakan pendapatan global sebuah film dalam dolar AS berdasarkan budget, durasi, skor popularitas, jumlah pemeran dan kru, tahun dan bulan rilis, genre utama, bahasa asli, serta status seri film.

- Model: Random Forest (pipeline scikit-learn, hasil perbandingan beberapa model regresi di notebook)
- Data: kompetisi Kaggle TMDB Box Office Prediction, https://www.kaggle.com/competitions/tmdb-box-office-prediction
- Target: log(1 + revenue), lalu dikembalikan ke dolar AS saat ditampilkan

## Isi folder

| Berkas | Fungsi |
|---|---|
| `app.py` | Logika web dan prediksi |
| `templates/index.html` | Halaman prediksi satu film |
| `templates/massal.html` | Halaman prediksi massal dari CSV |
| `model_app.joblib` | Model dan nilai default fitur yang sudah dilatih |
| `metrik.json` | Hasil evaluasi model yang tampil di halaman |
| `requirements.txt` | Daftar library |
| `Procfile` | Perintah menjalankan web di server |

## Fitur

Prediksi satu film dengan contoh cepat, penilaian ROI, perbandingan 12 bulan rilis, perbandingan genre, riwayat prediksi di browser, tombol salin ringkasan, dan prediksi massal dari file CSV.

## Menjalankan di komputer sendiri

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Buka http://localhost:5000.

## Deploy gratis ke Render

1. Unggah semua isi folder ini ke repository GitHub (jangan ikut folder `venv`).
2. Di render.com pilih New > Web Service, lalu hubungkan repository.
3. Build Command `pip install -r requirements.txt`, Start Command `gunicorn app:app`, Instance Type Free.
4. Tambahkan Environment Variable `PYTHON_VERSION` bernilai `3.11.9`.
5. Setelah status Live, alamat seperti `https://nama-layanan.onrender.com` siap dipakai.

Catatan: versi scikit-learn di `requirements.txt` harus sama dengan versi saat model disimpan di Colab. Paket gratis Render akan tidur jika lama tidak dibuka.

## Cara kerja singkat

1. Pengguna mengisi data film di form.
2. Isian divalidasi (angka dan rentang), fitur yang tidak ditanyakan diisi nilai tengah dari data latih.
3. Pipeline (pengolahan fitur dan Random Forest) menghitung log pendapatan, lalu `expm1` mengembalikannya ke dolar.
4. Untuk grafik bulan dan genre, model dijalankan ulang dengan satu fitur diganti sambil data lain tetap.
5. Rasio terhadap budget diberi label: di bawah 1x berpotensi rugi, 1x sampai 2x tipis, 2x sampai 4x berpeluang untung, di atas 4x berpotensi laris.

## Keterbatasan

- Pendapatan film sangat dipengaruhi faktor di luar data (pemasaran, kualitas cerita, pesaing rilis), sehingga hasil hanya perkiraan kasar.
- `popularity` diukur setelah film beredar, sehingga kurang realistis dipakai sebelum rilis.
- Data berasal dari film sampai sekitar 2017, sehingga angka film terbaru kurang mewakili.
- Batas rasio ROI hanyalah aturan praktis, bukan hasil perhitungan model.
