import json
import os

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Cuan Film", page_icon="🎬", layout="wide")
BASE = os.path.dirname(os.path.abspath(__file__))

GENRE = ["Drama", "Comedy", "Action", "Adventure", "Horror", "Crime", "Thriller", "Lainnya"]
BAHASA = {"en": "Inggris", "fr": "Prancis", "ru": "Rusia", "es": "Spanyol",
          "hi": "Hindi", "ja": "Jepang", "lainnya": "Lainnya"}
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
         "Agustus", "September", "Oktober", "November", "Desember"]
KOLOM_CSV = ["budget", "runtime", "popularity", "cast_size", "crew_size", "release_year",
             "release_month", "main_genre", "bahasa", "has_collection"]
CONTOH_CSV = (",".join(KOLOM_CSV) + "\n50000000,110,8,25,45,2015,6,Drama,en,0\n"
              "180000000,140,60,60,300,2015,5,Action,en,1\n5000000,95,12,15,35,2016,10,Horror,en,0\n")

AWAL = dict(budget=50_000_000, runtime=110, popularity=8.0, cast_size=25, crew_size=45,
            release_year=2015, bulan="Juni", genre="Drama", bahasa="en", koleksi=False)
PRESET = {
    "Blockbuster aksi": dict(budget=180_000_000, runtime=140, popularity=60.0, cast_size=60, crew_size=300,
                             release_year=2015, bulan="Mei", genre="Action", bahasa="en", koleksi=True),
    "Drama indie": dict(budget=8_000_000, runtime=105, popularity=10.0, cast_size=20, crew_size=40,
                        release_year=2014, bulan="Oktober", genre="Drama", bahasa="en", koleksi=False),
    "Horor hemat": dict(budget=5_000_000, runtime=95, popularity=12.0, cast_size=15, crew_size=35,
                        release_year=2016, bulan="Oktober", genre="Horror", bahasa="en", koleksi=False),
    "Komedi keluarga": dict(budget=40_000_000, runtime=100, popularity=14.0, cast_size=30, crew_size=80,
                            release_year=2013, bulan="Desember", genre="Comedy", bahasa="en", koleksi=False),
}


@st.cache_resource
def muat_model():
    d = joblib.load(os.path.join(BASE, "model_app.joblib"))
    return d["pipeline"], d["kolom"], d["default"]


@st.cache_data
def muat_metrik():
    try:
        with open(os.path.join(BASE, "metrik.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


try:
    PIPA, KOLOM, DEFAULT = muat_model()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.info("Samakan versi scikit-learn di requirements.txt dengan versi saat model disimpan di Colab, "
            "lalu jalankan ulang (Reboot) aplikasinya.")
    st.stop()
METRIK = muat_metrik()


def titik(n):
    return f"{n:,.0f}".replace(",", ".")


def singkat(usd):
    if usd >= 1e9:
        return f"US$ {usd / 1e9:.2f} M".replace(".", ",")
    if usd >= 1e6:
        return "US$ " + f"{usd / 1e6:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".") + " jt"
    return f"US$ {usd / 1e3:,.0f} rb".replace(",", ".")


def prediksi_banyak(daftar):
    X = pd.DataFrame(daftar)[KOLOM]
    return [float(v) for v in np.expm1(PIPA.predict(X))]


def label_roi(r):
    if r < 1:
        return "Berpotensi rugi", "error"
    if r < 2:
        return "Tipis, belum tentu balik modal", "warning"
    if r < 4:
        return "Berpeluang untung", "success"
    return "Berpotensi laris manis", "success"


for k, v in AWAL.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("riwayat", [])


def pakai_preset(nama):
    for k, v in PRESET[nama].items():
        st.session_state[k] = v


def hitung():
    s = st.session_state
    try:
        baris = dict(DEFAULT)
        baris.update(budget=s.budget, runtime=s.runtime, popularity=s.popularity, cast_size=s.cast_size,
                     crew_size=s.crew_size, release_year=s.release_year,
                     release_month=BULAN.index(s.bulan) + 1, main_genre=s.genre, bahasa=s.bahasa,
                     has_collection=int(s.koleksi))
        pred = prediksi_banyak([baris])[0]
        nb = prediksi_banyak([{**baris, "release_month": m} for m in range(1, 13)])
        ng = prediksi_banyak([{**baris, "main_genre": g} for g in GENRE])
        roi = pred / s.budget
        teks, tipe = label_roi(roi)
        ib = nb.index(max(nb))
        if ib == BULAN.index(s.bulan):
            info = f"{BULAN[ib]} sudah jadi bulan rilis terbaik untuk film ini."
        else:
            info = f"Kalau dirilis {BULAN[ib]}, estimasinya naik sekitar {(max(nb) / pred - 1) * 100:.0f}% dibanding bulan pilihanmu."
        s["hasil"] = dict(pred=pred, roi=roi, teks=teks, tipe=tipe, nb=nb, ib=ib, ng=ng, info=info)
        s["riwayat"] = ([dict(Estimasi=f"US$ {titik(pred)}", Genre=s.genre, Bulan=s.bulan,
                              Tahun=s.release_year, Budget=f"US$ {titik(s.budget)}")] + s["riwayat"])[:6]
    except Exception as e:
        s["hasil"] = dict(galat=str(e))


# ---------- Tampilan ----------
with st.sidebar:
    st.header("Info model")
    st.write(f"**Model:** {METRIK.get('model', 'Regresi')}")
    for k, nama in (("r2", "R²"), ("rmse", "RMSE"), ("mae", "MAE")):
        if METRIK.get(k) is not None:
            st.write(f"**{nama}:** {METRIK[k]}")
    st.caption("RMSE dan MAE dalam skala log. Hasil hanya perkiraan kasar, karena pendapatan film "
               "dipengaruhi banyak faktor yang tidak ada di data.")

st.title("🎬 Berapa cuan filmmu di bioskop?")
st.write("Isi data film atau pilih contoh cepat. Model machine learning memperkirakan pendapatan globalnya, "
         "lalu membandingkan bulan rilis dan genre terbaik.")

tab1, tab2 = st.tabs(["Prediksi satu film", "Prediksi massal (CSV)"])

with tab1:
    st.caption("Coba contoh cepat:")
    kolom_p = st.columns(len(PRESET))
    for kc, nama in zip(kolom_p, PRESET):
        kc.button(nama, on_click=pakai_preset, args=(nama,), key=f"p_{nama}")

    a, b, c = st.columns(3)
    a.number_input("Budget (USD)", min_value=100_000, max_value=500_000_000, step=1_000_000, key="budget")
    b.number_input("Durasi (menit)", min_value=40, max_value=300, step=1, key="runtime")
    c.number_input("Skor popularitas (skala TMDB)", min_value=0.0, max_value=300.0, step=1.0, key="popularity")
    d, e, f = st.columns(3)
    d.number_input("Jumlah pemeran", min_value=1, max_value=300, step=1, key="cast_size")
    e.number_input("Jumlah kru", min_value=1, max_value=500, step=1, key="crew_size")
    f.number_input("Tahun rilis", min_value=1950, max_value=2030, step=1, key="release_year")
    g, h, i = st.columns(3)
    g.selectbox("Bulan rilis", BULAN, key="bulan")
    h.selectbox("Genre utama", GENRE, key="genre")
    i.selectbox("Bahasa asli film", list(BAHASA), format_func=lambda k: BAHASA[k], key="bahasa")
    st.checkbox("Bagian dari seri atau waralaba", key="koleksi")
    st.button("Prediksi pendapatan", type="primary", on_click=hitung)

    hasil = st.session_state.get("hasil")
    if hasil and "galat" in hasil:
        st.error(f"Prediksi gagal: {hasil['galat']}")
    elif hasil:
        m1, m2 = st.columns(2)
        m1.metric("Estimasi pendapatan", f"US$ {titik(hasil['pred'])}")
        m2.metric("Rasio terhadap budget", f"{hasil['roi']:.1f}x")
        getattr(st, hasil["tipe"])(f"{hasil['teks']}. Biasanya film perlu sekitar 2x budget untuk balik "
                                   "modal setelah bagi hasil bioskop.")

        k1, k2 = st.columns(2)
        with k1:
            st.subheader("Bulan rilis terbaik")
            dfb = pd.DataFrame({"Bulan": [x[:3] for x in BULAN], "Estimasi (USD)": [round(v) for v in hasil["nb"]],
                                "Terbaik": [j == hasil["ib"] for j in range(12)]})
            st.altair_chart(alt.Chart(dfb).mark_bar().encode(
                x=alt.X("Bulan", sort=None), y="Estimasi (USD)",
                color=alt.Color("Terbaik:N", scale=alt.Scale(domain=[True, False], range=["#F2B632", "#5A64A8"]),
                                legend=None),
                tooltip=["Bulan", "Estimasi (USD)"]).properties(height=280))
            st.info(hasil["info"])
        with k2:
            st.subheader("Genre mana yang paling cuan?")
            dfg = pd.DataFrame({"Genre": GENRE, "Estimasi (USD)": [round(v) for v in hasil["ng"]]})
            dfg["Dipilih"] = dfg["Genre"] == st.session_state.genre
            st.altair_chart(alt.Chart(dfg).mark_bar().encode(
                y=alt.Y("Genre", sort="-x"), x="Estimasi (USD)",
                color=alt.Color("Dipilih:N", scale=alt.Scale(domain=[True, False], range=["#F2B632", "#5A64A8"]),
                                legend=None),
                tooltip=["Genre", "Estimasi (USD)"]).properties(height=280))
            st.info(f"Genre dengan estimasi tertinggi: {dfg.sort_values('Estimasi (USD)').iloc[-1]['Genre']}.")

    if st.session_state["riwayat"]:
        with st.expander("Riwayat prediksi (sesi ini)"):
            st.dataframe(pd.DataFrame(st.session_state["riwayat"]))

with tab2:
    st.write("Unggah CSV berisi banyak film sekaligus (maksimal 500 baris). Kolom wajib: "
             + ", ".join(f"`{k}`" for k in KOLOM_CSV) + ".")
    st.caption("main_genre: " + ", ".join(GENRE) + ". bahasa: en, fr, ru, es, hi, ja, lainnya. "
               "has_collection: 1 (seri) atau 0.")
    st.download_button("Unduh contoh CSV", CONTOH_CSV, "contoh_film.csv", "text/csv")
    berkas = st.file_uploader("Unggah file CSV", type="csv")
    if berkas is not None:
        try:
            df = pd.read_csv(berkas)
        except Exception:
            df = None
            st.error("File tidak bisa dibaca sebagai CSV.")
        if df is not None:
            kurang = [k for k in KOLOM_CSV if k not in df.columns]
            if kurang:
                st.error("Kolom belum ada: " + ", ".join(kurang))
            elif len(df) == 0 or len(df) > 500:
                st.error("Jumlah baris harus antara 1 dan 500.")
            else:
                try:
                    baris = []
                    for _, r in df.iterrows():
                        bb = dict(DEFAULT)
                        bb.update({k: r[k] for k in KOLOM_CSV})
                        baris.append(bb)
                    df["estimasi_pendapatan_usd"] = [round(v) for v in prediksi_banyak(baris)]
                    df["rasio_terhadap_budget"] = (df["estimasi_pendapatan_usd"] / df["budget"]).round(2)
                    st.success(f"{len(df)} film berhasil diprediksi.")
                    st.dataframe(df)
                    st.download_button("Unduh hasil (CSV)", df.to_csv(index=False), "hasil_prediksi.csv", "text/csv")
                except Exception as e:
                    st.error(f"Prediksi gagal, cek isi tiap kolom: {e}")
