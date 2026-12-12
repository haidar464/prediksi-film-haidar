import json
import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, render_template, request

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)

GENRE = ["Drama", "Comedy", "Action", "Adventure", "Horror", "Crime", "Thriller", "Lainnya"]
BAHASA = {"en": "Inggris", "fr": "Prancis", "ru": "Rusia", "es": "Spanyol",
          "hi": "Hindi", "ja": "Jepang", "lainnya": "Lainnya"}
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
         "Agustus", "September", "Oktober", "November", "Desember"]

FIELDS = [
    {"name": "budget", "label": "Budget", "hint": "USD", "min": 100000, "max": 500000000, "default": 50000000},
    {"name": "runtime", "label": "Durasi", "hint": "menit", "min": 40, "max": 300, "default": 110},
    {"name": "popularity", "label": "Skor popularitas", "hint": "skala TMDB", "min": 0, "max": 300, "default": 8},
    {"name": "cast_size", "label": "Jumlah pemeran", "hint": "orang", "min": 1, "max": 300, "default": 25},
    {"name": "crew_size", "label": "Jumlah kru", "hint": "orang", "min": 1, "max": 500, "default": 45},
    {"name": "release_year", "label": "Tahun rilis", "hint": "", "min": 1950, "max": 2030, "default": 2015},
]

try:
    D = joblib.load(os.path.join(BASE, "model_app.joblib"))
    PIPA, KOLOM, DEFAULT = D["pipeline"], D["kolom"], D["default"]
    ERR_MODEL = None
except Exception as e:
    PIPA, KOLOM, DEFAULT, ERR_MODEL = None, None, None, str(e)

try:
    with open(os.path.join(BASE, "metrik.json"), encoding="utf-8") as f:
        METRIK = json.load(f)
except Exception:
    METRIK = {}


def titik(n):
    return f"{n:,.0f}".replace(",", ".")


def singkat(usd):
    if usd >= 1e9:
        return f"US$ {usd / 1e9:.2f} M".replace(".", ",")
    if usd >= 1e6:
        return "US$ " + f"{usd / 1e6:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".") + " jt"
    return f"US$ {usd / 1e3:,.0f} rb".replace(",", ".")


def prediksi_banyak(daftar_baris):
    X = pd.DataFrame(daftar_baris)[KOLOM]
    return [float(v) for v in np.expm1(PIPA.predict(X))]


def label_roi(r):
    if r < 1:
        return "Berpotensi rugi", "merah"
    if r < 2:
        return "Tipis, belum tentu balik modal", "kuning"
    if r < 4:
        return "Berpeluang untung", "hijau"
    return "Berpotensi laris manis", "hijau"


@app.route("/", methods=["GET", "POST"])
def index():
    nilai = {f["name"]: f["default"] for f in FIELDS}
    nilai.update(bulan="6", genre="Drama", bahasa="en", koleksi=False)
    hasil, galat, grafik_bulan, grafik_genre = None, [], [], []

    if request.method == "POST":
        data = {}
        for f in FIELDS:
            mentah = request.form.get(f["name"], "").strip()
            nilai[f["name"]] = mentah
            try:
                v = float(mentah)
            except ValueError:
                galat.append(f"{f['label']} harus berupa angka.")
                continue
            if not (f["min"] <= v <= f["max"]):
                galat.append(f"{f['label']} harus antara {titik(f['min'])} dan {titik(f['max'])}.")
                continue
            data[f["name"]] = v

        bulan = request.form.get("bulan", "")
        genre = request.form.get("genre", "")
        bahasa = request.form.get("bahasa", "")
        nilai.update(bulan=bulan, genre=genre, bahasa=bahasa, koleksi=bool(request.form.get("koleksi")))
        if bulan not in [str(i) for i in range(1, 13)]:
            galat.append("Bulan rilis tidak valid.")
        if genre not in GENRE:
            galat.append("Genre tidak valid.")
        if bahasa not in BAHASA:
            galat.append("Bahasa tidak valid.")
        if PIPA is None:
            galat.append("Model belum dimuat. Cek file model_app.joblib.")

        if not galat:
            baris = dict(DEFAULT)
            baris.update(data)
            baris.update(release_month=int(bulan), main_genre=genre, bahasa=bahasa,
                         has_collection=int(nilai["koleksi"]))
            try:
                pred = prediksi_banyak([baris])[0]
                roi = pred / data["budget"]
                teks_roi, kelas_roi = label_roi(roi)

                # Fitur 1: bandingkan 12 bulan rilis
                nb = prediksi_banyak([{**baris, "release_month": m} for m in range(1, 13)])
                mx = max(nb)
                ib = nb.index(mx)
                grafik_bulan = [{"nama": BULAN[i][:3], "penuh": BULAN[i], "nilai": singkat(v),
                                 "persen": max(6, round(v / mx * 100)), "terbaik": i == ib,
                                 "dipilih": i + 1 == int(bulan)} for i, v in enumerate(nb)]
                if ib + 1 == int(bulan):
                    info_bulan = f"{BULAN[ib]} sudah jadi bulan rilis terbaik untuk film ini."
                else:
                    info_bulan = (f"Kalau dirilis {BULAN[ib]}, estimasinya naik sekitar "
                                  f"{(mx / pred - 1) * 100:.0f}% dibanding bulan pilihanmu.")

                # Fitur 2: bandingkan semua genre
                ng = prediksi_banyak([{**baris, "main_genre": g} for g in GENRE])
                mg = max(ng)
                urut = sorted(zip(GENRE, ng), key=lambda t: -t[1])
                grafik_genre = [{"nama": g, "nilai": singkat(v), "persen": max(6, round(v / mg * 100)),
                                 "dipilih": g == genre} for g, v in urut]

                hasil = {"angka": titik(pred), "mentah": round(pred), "singkat": singkat(pred),
                         "roi": f"{roi:.1f}".replace(".", ","), "teks_roi": teks_roi, "kelas_roi": kelas_roi,
                         "info_bulan": info_bulan, "genre_terbaik": urut[0][0]}
            except Exception as e:
                galat.append(f"Prediksi gagal: {e}")

    return render_template("index.html", fields=FIELDS, nilai=nilai, genres=GENRE, bahasa=BAHASA,
                           bulan=BULAN, hasil=hasil, galat=galat, err_model=ERR_MODEL, metrik=METRIK,
                           gbulan=grafik_bulan, ggenre=grafik_genre)


KOLOM_CSV = ["budget", "runtime", "popularity", "cast_size", "crew_size", "release_year",
             "release_month", "main_genre", "bahasa", "has_collection"]
CONTOH_CSV = (",".join(KOLOM_CSV) + "\n"
              "50000000,110,8,25,45,2015,6,Drama,en,0\n"
              "180000000,140,60,60,300,2015,5,Action,en,1\n"
              "5000000,95,12,15,35,2016,10,Horror,en,0\n")


@app.route("/contoh.csv")
def contoh_csv():
    return Response(CONTOH_CSV, mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=contoh_film.csv"})


@app.route("/massal", methods=["GET", "POST"])
def massal():
    galat, tabel, csv_hasil, total = [], None, None, 0
    if request.method == "POST":
        berkas = request.files.get("berkas")
        if PIPA is None:
            galat.append("Model belum dimuat. Cek file model_app.joblib.")
        elif not berkas or not berkas.filename:
            galat.append("Pilih file CSV dulu.")
        else:
            try:
                df = pd.read_csv(berkas)
            except Exception:
                df = None
                galat.append("File tidak bisa dibaca sebagai CSV.")
            if df is not None:
                kurang = [k for k in KOLOM_CSV if k not in df.columns]
                if kurang:
                    galat.append("Kolom belum ada: " + ", ".join(kurang))
                elif len(df) == 0 or len(df) > 500:
                    galat.append("Jumlah baris harus antara 1 dan 500.")
                else:
                    try:
                        baris = []
                        for _, r in df.iterrows():
                            b = dict(DEFAULT)
                            b.update({k: r[k] for k in KOLOM_CSV})
                            baris.append(b)
                        df["estimasi_pendapatan_usd"] = [round(v) for v in prediksi_banyak(baris)]
                        df["rasio_terhadap_budget"] = (df["estimasi_pendapatan_usd"] / df["budget"]).round(2)
                        total = len(df)
                        tabel = df.head(50).to_dict("records")
                        csv_hasil = df.to_csv(index=False)
                    except Exception as e:
                        galat.append(f"Prediksi gagal, cek isi tiap kolom: {e}")
    return render_template("massal.html", galat=galat, tabel=tabel, csv_hasil=csv_hasil,
                           total=total, kolom=KOLOM_CSV, err_model=ERR_MODEL)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
