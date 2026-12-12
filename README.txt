LANGKAH SEBELUM HOSTING
1. Di Colab, jalankan sel ini setelah pipa_terbaik terbentuk, lalu download model_app.joblib:
     default = {k: X[k].median() for k in fitur_angka}
     default.update({k: X[k].mode()[0] for k in fitur_kategori})
     joblib.dump({"pipeline": pipa_terbaik, "kolom": list(X.columns), "default": default},
                 "model_app.joblib", compress=3)
2. Taruh model_app.joblib di folder ini (sejajar dengan app.py).
3. Di requirements.txt, ubah "scikit-learn" jadi versi yang sama dengan Colab, misalnya scikit-learn==1.6.1
   (cek: import sklearn; print(sklearn.__version__)).
4. Isi metrik.json dengan angka hasil evaluasimu (r2, rmse, mae). Nilai null tidak ditampilkan.

JALANKAN DI LAPTOP
   pip install -r requirements.txt
   python app.py        -> buka http://localhost:5000

HOSTING GRATIS (Render)
   Upload folder ini ke GitHub, lalu di render.com: New > Web Service > pilih repo.
   Build Command : pip install -r requirements.txt
   Start Command : gunicorn app:app
   (Paket gratis akan tidur kalau lama tidak dibuka, buka sekali sebelum demo.)
