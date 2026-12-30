"""Dashboard risiko DBD Kabupaten Kubu Raya (data simulasi). Jalankan: streamlit run app.py"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import auc, classification_report, confusion_matrix, roc_curve

BASE = Path(__file__).parent
KELAS = ["Rendah", "Sedang", "Tinggi"]
WARNA = {"Rendah": "#2e7d32", "Sedang": "#f9a825", "Tinggi": "#c62828"}
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni",
         "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
NUM = ["curah_hujan_mm_lag1", "suhu_c_lag1", "kelembapan_pct_lag1", "kepadatan",
       "insidensi_lag1", "insidensi_lag2", "bulan_sin", "bulan_cos"]
FITUR = NUM + ["kecamatan"]
KOLOM_METRIK = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_macro",
                "precision_weighted", "recall_weighted", "f1_weighted", "roc_auc_weighted", "recall_Tinggi"]

st.set_page_config(
    page_title="Risiko DBD Kubu Raya",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# GAYA VISUAL (CSS adaptif Light & Dark mode - tidak memengaruhi logika data)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 55%, #2c5364 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.1rem;
        box-shadow: 0 10px 28px rgba(15, 32, 39, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #e2f1f8;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.7rem;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        line-height: 1.25;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #cfe4ee;
        margin: 0;
        line-height: 1.5;
    }
    .kpi-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 14px;
        padding: 1rem 1.2rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04);
    }
    .kpi-label {
        font-size: 0.8rem;
        font-weight: 600;
        opacity: 0.75;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.8rem;
        opacity: 0.72;
        margin-top: 0.25rem;
    }
    .risk-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 14px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 0.75rem;
    }
    .risk-pill {
        display: inline-block;
        padding: 0.22rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: 0.03em;
    }
    .sidebar-box {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.85rem;
        font-size: 0.88rem;
    }
    /* Gaya tab agar lebih tegas dan modern */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid rgba(128, 128, 128, 0.2);
        padding-bottom: 0.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def gaya_plot(fig, tinggi=None):
    """Seragamkan gaya visual grafik Plotly tanpa mengubah data."""
    layout = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, system-ui, -apple-system, sans-serif", "size": 12},
        "title_font": {"size": 15},
        "margin": {"l": 20, "r": 20, "t": 50, "b": 25},
        "xaxis": {"gridcolor": "rgba(128,128,128,0.14)", "zerolinecolor": "rgba(128,128,128,0.2)"},
        "yaxis": {"gridcolor": "rgba(128,128,128,0.14)", "zerolinecolor": "rgba(128,128,128,0.2)"},
    }
    if tinggi is not None:
        layout["height"] = tinggi
    fig.update_layout(**layout)
    return fig


def kartu_kpi(label, nilai, sub="", aksen="#2c5364"):
    """Render kartu metrik ringkas."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid {aksen};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{nilai}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# FUNGSI INTI (TIDAK DIUBAH SAMA SEKALI)
# ---------------------------------------------------------------------------
@st.cache_data
def muat_data():
    return pd.read_excel(BASE / "data_dbd_kuburaya_normalized.xlsx", sheet_name=None)


@st.cache_resource
def muat_model():
    return {"Random Forest": joblib.load(BASE / "model_rf.pkl"),
            "XGBoost": joblib.load(BASE / "model_xgb.pkl")}


def prediksi(model, X):
    """Kembalikan kelas dan probabilitas per kelas."""
    proba = model.predict_proba(X[FITUR])
    return [KELAS[i] for i in proba.argmax(axis=1)], proba


def fitur_bulan_berikutnya(data):
    """Susun fitur satu bulan setelah data terakhir untuk setiap kecamatan."""
    baris = []
    for nama, g in data.sort_values(["tahun", "bulan"]).groupby("kecamatan"):
        t1, t2 = g.iloc[-1], g.iloc[-2]
        bulan = int(t1.bulan) % 12 + 1
        baris.append({
            "kecamatan": nama, "tahun": int(t1.tahun) + (bulan == 1), "bulan": bulan,
            "curah_hujan_mm_lag1": t1.curah_hujan_mm, "suhu_c_lag1": t1.suhu_c,
            "kelembapan_pct_lag1": t1.kelembapan_pct, "kepadatan": t1.kepadatan,
            "insidensi_lag1": t1.kasus_dbd / t1.penduduk * 1e5, "insidensi_lag2": t2.kasus_dbd / t2.penduduk * 1e5,
            "bulan_sin": np.sin(2 * np.pi * bulan / 12), "bulan_cos": np.cos(2 * np.pi * bulan / 12),
            "lat": t1.lat, "lon": t1.lon, "penduduk": t1.penduduk,
        })
    return pd.DataFrame(baris)


sheets, MODEL = muat_data(), muat_model()
data = sheets["data_kuburaya"]
uji = data[data["split"] == "uji"]
y_uji = uji["risiko"].map(KELAS.index)

# ---------------------------------------------------------------------------
# SIDEBAR INFORMASI & LEGENDA
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🦟 Monitor Risiko DBD")
    st.caption("Kabupaten Kubu Raya • Kalimantan Barat")

    st.markdown(
        f"""
        <div class="sidebar-box">
            <strong>Ringkasan Dataset</strong><br/>
            • Kecamatan: <b>{data["kecamatan"].nunique()}</b> wilayah<br/>
            • Rentang data: <b>{int(data["tahun"].min())}–{int(data["tahun"].max())}</b><br/>
            • Observasi: <b>{f"{len(data):,}".replace(",", ".")}</b> baris<br/>
            • Model aktif: <b>{", ".join(MODEL.keys())}</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Legenda Tingkat Risiko**")
    st.markdown(
        f"""
        <div style="display:flex; gap:6px; flex-wrap:wrap; margin-bottom:1rem;">
            <span class="risk-pill" style="background:{WARNA['Rendah']};">Rendah</span>
            <span class="risk-pill" style="background:{WARNA['Sedang']};">Sedang</span>
            <span class="risk-pill" style="background:{WARNA['Tinggi']};">Tinggi</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-box">
            <strong>Sumber Cuaca</strong><br/>
            Reanalisis Open-Meteo.com (CC BY 4.0), satu titik di Kabupaten Kubu Raya, 2015–2024.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info("Gunakan tab di halaman utama untuk meninjau evaluasi model, tren historis, peta sebaran, dan simulasi input.", icon="ℹ️")

# ---------------------------------------------------------------------------
# HERO HEADER & PERINGATAN DATA SIMULASI
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">Sistem Pemantauan &amp; Prediksi • Data Simulasi</div>
        <div class="hero-title">Prediksi dan Pemetaan Risiko DBD Kabupaten Kubu Raya</div>
        <div class="hero-subtitle">
            Evaluasi komparatif model Random Forest &amp; XGBoost berbasis indikator iklim, kepadatan penduduk,
            dan histori insidensi bulanan (2015–2024).
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "**Kasus DBD masih simulasi.** Hasil model dan peta di halaman ini bukan kondisi DBD yang "
    "sebenarnya dan tidak boleh dipakai untuk keputusan kesehatan. Ganti dengan data kasus dari Dinkes.",
    icon="⚠️",
)

# ---------------------------------------------------------------------------
# TAB UTAMA
# ---------------------------------------------------------------------------
tab_metrik, tab_data, tab_peta, tab_form = st.tabs(
    ["📊 Perbandingan Model", "📈 Data & Tren", "🗺️ Peta Risiko", "🧪 Simulasi Prediksi"]
)

# ===========================================================================
# TAB 1: PERBANDINGAN MODEL
# ===========================================================================
with tab_metrik:
    def tampil_metrik(nama_sheet, judul):
        if nama_sheet not in sheets:
            return None
        t = sheets[nama_sheet].set_index("model")[KOLOM_METRIK]
        st.subheader(judul)
        st.dataframe(t.style.format("{:.3f}", na_rep="-"), width="stretch")
        return t

    with st.container(border=True):
        t = tampil_metrik("metrik_uji", "Data uji Kubu Raya (simulasi, split stratified 20%)")
        st.caption("Baseline persistensi: risiko bulan ini dianggap sama dengan kelas bulan lalu. "
                   "Model layak dipakai bila melampaui baseline ini. Regresi logistik hanya pembanding, "
                   "tidak dipakai untuk peta dan simulasi.")

        if t is not None:
            model_names = list(MODEL)
            k1, k2, k3 = st.columns(3)
            best_f1 = t.loc[model_names, "f1_macro"].idxmax()
            best_auc = t.loc[model_names, "roc_auc_macro"].idxmax()
            best_rec = t.loc[model_names, "recall_Tinggi"].idxmax()
            with k1:
                kartu_kpi("F1 Macro Terbaik", f"{t.loc[best_f1, 'f1_macro']:.3f}", f"Unggul: {best_f1} (split 80:20)", "#1e88e5")
            with k2:
                kartu_kpi("ROC-AUC Macro Terbaik", f"{t.loc[best_auc, 'roc_auc_macro']:.3f}", f"Unggul: {best_auc} (split 80:20)", "#00897b")
            with k3:
                kartu_kpi("Recall Risiko Tinggi", f"{t.loc[best_rec, 'recall_Tinggi']:.3f}", f"Unggul: {best_rec} (split 80:20)", WARNA["Tinggi"])

            st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
            grafik = t.loc[list(MODEL), KOLOM_METRIK[:5]].T.reset_index(names="metrik")
            fig = px.bar(
                grafik, x="metrik", y=list(MODEL), barmode="group", range_y=[0, 1.08],
                text_auto=".3f", color_discrete_sequence=["#1e88e5", "#ef6c00"],
                title="Perbandingan Metrik Utama pada Data Uji",
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(yaxis_title="Nilai", xaxis_title=None, legend_title_text="",
                              legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1})
            st.plotly_chart(gaya_plot(fig, 380), width="stretch")

    with st.container(border=True):
        st.subheader("Diagnostik Rinci per Model")
        nama = st.radio("Pilih model untuk melihat rincian", list(MODEL), horizontal=True)
        proba = MODEL[nama].predict_proba(uji[FITUR])
        pred = proba.argmax(axis=1)

        st.markdown("**Precision, recall, F1, dan support per kelas**")
        laporan = classification_report(y_uji, pred, target_names=KELAS, output_dict=True, zero_division=0)
        laporan.pop("accuracy")
        st.dataframe(
            pd.DataFrame(laporan).T.style.format(
                {"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}", "support": "{:.0f}"}
            ),
            width="stretch",
        )

        kiri, kanan = st.columns(2)
        cm = confusion_matrix(y_uji, pred)
        fig = px.imshow(
            cm, x=KELAS, y=KELAS, text_auto=True, color_continuous_scale="Blues",
            labels={"x": "Prediksi", "y": "Aktual"}, title=f"Confusion Matrix — {nama}",
        )
        fig.update_layout(coloraxis_showscale=False)
        kiri.plotly_chart(gaya_plot(fig, 400), width="stretch")

        kurva = []
        for i, k in enumerate(KELAS):
            fpr, tpr, _ = roc_curve((y_uji == i).astype(int), proba[:, i])
            kurva.append(pd.DataFrame({"FPR": fpr, "TPR": tpr, "kelas": f"{k} (AUC {auc(fpr, tpr):.3f})"}))
        fig = px.line(
            pd.concat(kurva), x="FPR", y="TPR", color="kelas",
            color_discrete_sequence=[WARNA["Rendah"], WARNA["Sedang"], WARNA["Tinggi"]],
            title=f"Kurva ROC (One-vs-Rest) — {nama}",
        )
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash", "color": "gray"})
        fig.update_layout(legend={"x": 0.45, "y": 0.05, "title": None, "bgcolor": "rgba(0,0,0,0)"})
        kanan.plotly_chart(gaya_plot(fig, 400), width="stretch")

        imp = pd.Series(MODEL[nama]["model"].feature_importances_,
                        index=MODEL[nama]["pre"].get_feature_names_out()).sort_values()
        fig_imp = px.bar(
            imp, orientation="h", title=f"Feature Importance — {nama}",
            color=imp.values, color_continuous_scale="Teal",
        )
        fig_imp.update_layout(showlegend=False, coloraxis_showscale=False,
                              xaxis_title="Importance", yaxis_title=None)
        st.plotly_chart(gaya_plot(fig_imp, 520), width="stretch")

    with st.container(border=True):
        st.subheader("Evaluasi Lintas Skema & Validasi Silang")
        r = sheets["ringkasan_skema"].melt(id_vars="skema", var_name="model", value_name="F1 macro")
        fig_skema = px.bar(
            r, x="skema", y="F1 macro", color="model", barmode="group", range_y=[0, 1.08],
            text_auto=".3f", title="Ringkasan Tiga Skema Evaluasi (Simulasi)",
            color_discrete_sequence=["#1e88e5", "#ef6c00", "#7b4fa0", "#546e7a"],
        )
        fig_skema.update_traces(textposition="outside")
        fig_skema.update_layout(xaxis_title=None, legend_title_text="")
        st.plotly_chart(gaya_plot(fig_skema, 380), width="stretch")

        tampil_metrik("metrik_kronologis", "Uji kronologis simulasi (dua tahun terakhir sebagai data uji)")
        st.subheader("Cross-validation 5-fold x3 (simulasi)")
        st.dataframe(sheets["metrik_cv"].set_index("model").style.format("{:.3f}", na_rep="-"), width="stretch")

    with st.expander("⚖️ Sensitivitas Bobot Kelas & Pembanding Data Asli Kaggle", expanded=False):
        st.subheader("Sensitivitas bobot kelas (CV)")
        st.dataframe(
            sheets["sensitivitas_bobot"].style.format(
                {"accuracy": "{:.3f}", "f1_macro": "{:.3f}", "recall_Tinggi": "{:.3f}"}
            ),
            width="stretch", hide_index=True,
        )
        tampil_metrik("metrik_kaggle_asli", "Pembanding: data asli Kaggle (San Juan dan Iquitos), split stratified")
        tampil_metrik("metrik_kaggle_kronologis", "Pembanding: data asli Kaggle, uji kronologis")

# ===========================================================================
# TAB 2: DATA DAN TREN
# ===========================================================================
with tab_data:
    with st.container(border=True):
        pilih = st.multiselect(
            "Filter Kecamatan",
            sorted(data.kecamatan.unique()),
            default=sorted(data.kecamatan.unique()),
        )

    d = data[data.kecamatan.isin(pilih)]
    if d.empty:
        st.info("Pilih minimal satu kecamatan untuk menampilkan grafik dan tabel data.")
    else:
        d = d.assign(periode=pd.to_datetime(dict(year=d.tahun, month=d.bulan, day=1)))
        a, b, c = st.columns(3)
        with a:
            kartu_kpi("Total Kasus (Simulasi)", f"{int(d.kasus_dbd.sum()):,}".replace(",", "."),
                      f"Dari {len(pilih)} kecamatan terpilih", "#1e88e5")
        with b:
            kartu_kpi("Kecamatan-Bulan", f"{len(d):,}".replace(",", "."),
                      f"Periode {int(d.tahun.min())}–{int(d.tahun.max())}", "#00897b")
        with c:
            kartu_kpi("Proporsi Risiko Tinggi", f"{(d.risiko == 'Tinggi').mean():.1%}",
                      f"{int((d.risiko == 'Tinggi').sum())} observasi risiko Tinggi", WARNA["Tinggi"])

        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            fig_tren = px.area(
                d.groupby("periode", as_index=False).kasus_dbd.sum(),
                x="periode", y="kasus_dbd", title="Tren Kasus DBD Bulanan (Simulasi)",
                color_discrete_sequence=["#1e88e5"],
            )
            fig_tren.update_traces(line={"width": 2.4}, fillcolor="rgba(30, 136, 229, 0.14)")
            fig_tren.update_layout(xaxis_title="Periode", yaxis_title="Jumlah Kasus", hovermode="x unified")
            st.plotly_chart(gaya_plot(fig_tren, 360), width="stretch")

        kiri, kanan = st.columns(2)
        with kiri:
            with st.container(border=True):
                jumlah = d.risiko.value_counts().reindex(KELAS, fill_value=0).rename_axis("risiko").reset_index()
                fig_dist = px.bar(
                    jumlah, x="risiko", y="count", color="risiko", color_discrete_map=WARNA,
                    text_auto=True, title="Distribusi Kelas Risiko",
                )
                fig_dist.update_traces(textposition="outside")
                fig_dist.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Jumlah Observasi")
                st.plotly_chart(gaya_plot(fig_dist, 390), width="stretch")

        with kanan:
            with st.container(border=True):
                kor = d[["kasus_dbd", "curah_hujan_mm_lag1", "suhu_c_lag1", "kelembapan_pct_lag1",
                         "kepadatan", "insidensi_lag1"]].corr()
                fig_kor = px.imshow(
                    kor, text_auto=".2f", zmin=-1, zmax=1,
                    color_continuous_scale="RdBu_r", title="Matriks Korelasi Fitur",
                )
                st.plotly_chart(gaya_plot(fig_kor, 390), width="stretch")

        with st.expander("📋 Lihat Tabel Data Lengkap", expanded=False):
            st.dataframe(d.drop(columns=["periode", "bulan_sin", "bulan_cos"]), width="stretch", hide_index=True)

# ===========================================================================
# TAB 3: PETA RISIKO
# ===========================================================================
with tab_peta:
    berikut = fitur_bulan_berikutnya(data)
    label_berikut = f"{BULAN[int(berikut.bulan.iloc[0]) - 1]} {int(berikut.tahun.iloc[0])} (prediksi ke depan)"
    periode = data[["tahun", "bulan"]].drop_duplicates().sort_values(["tahun", "bulan"], ascending=False)
    opsi = {label_berikut: None} | {f"{BULAN[r.bulan - 1]} {r.tahun}": (r.tahun, r.bulan)
                                    for r in periode.itertuples()}

    with st.container(border=True):
        a, b = st.columns(2)
        nama = a.selectbox("Pilih Model", list(MODEL), key="model_peta")
        pilihan = b.selectbox("Pilih Periode", list(opsi))

    p = berikut.copy() if opsi[pilihan] is None else data[
        (data.tahun == opsi[pilihan][0]) & (data.bulan == opsi[pilihan][1])].copy()
    p["prediksi"], proba = prediksi(MODEL[nama], p)
    for i, k in enumerate(KELAS):
        p[f"P({k})"] = proba[:, i].round(3)

    c1, c2, c3 = st.columns(3)
    with c1:
        kartu_kpi("Risiko Tinggi", f"{int((p['prediksi'] == 'Tinggi').sum())} Kec.",
                  f"Periode: {pilihan}", WARNA["Tinggi"])
    with c2:
        kartu_kpi("Risiko Sedang", f"{int((p['prediksi'] == 'Sedang').sum())} Kec.",
                  f"Model: {nama}", WARNA["Sedang"])
    with c3:
        kartu_kpi("Risiko Rendah", f"{int((p['prediksi'] == 'Rendah').sum())} Kec.",
                  f"Total {len(p)} kecamatan", WARNA["Rendah"])

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        fig = px.scatter_map(
            p, lat="lat", lon="lon", color="prediksi", size="penduduk", size_max=35,
            hover_name="kecamatan", color_discrete_map=WARNA,
            category_orders={"prediksi": KELAS}, zoom=7.8,
            center={"lat": -0.32, "lon": 109.42}, height=560, map_style="open-street-map",
            hover_data={"lat": False, "lon": False, "P(Tinggi)": True, "kepadatan": True},
        )
        fig.update_layout(
            margin={"l": 0, "r": 0, "t": 0, "b": 0},
            legend_title_text="Prediksi risiko",
            legend={"bgcolor": "rgba(255,255,255,0.85)", "font": {"color": "#111111"}},
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Lokasi titik adalah perkiraan, bukan batas administrasi. Ukuran titik mengikuti jumlah penduduk. "
            "Periode historis mencakup baris latih, sehingga kecocokannya tidak mencerminkan akurasi model."
        )

    with st.container(border=True):
        st.subheader("Peringkat Probabilitas Risiko per Kecamatan")
        kolom = ["kecamatan", "prediksi"] + (["risiko"] if "risiko" in p else []) + [f"P({k})" for k in KELAS]
        tabel_peta = p.sort_values("P(Tinggi)", ascending=False)[kolom].rename(columns={"risiko": "label data"})
        st.dataframe(
            tabel_peta,
            width="stretch",
            hide_index=True,
            column_config={
                "P(Rendah)": st.column_config.ProgressColumn("P(Rendah)", min_value=0.0, max_value=1.0, format="%.3f"),
                "P(Sedang)": st.column_config.ProgressColumn("P(Sedang)", min_value=0.0, max_value=1.0, format="%.3f"),
                "P(Tinggi)": st.column_config.ProgressColumn("P(Tinggi)", min_value=0.0, max_value=1.0, format="%.3f"),
            },
        )

# ===========================================================================
# TAB 4: SIMULASI PREDIKSI
# ===========================================================================
with tab_form:
    st.markdown("Model memperkirakan risiko pada **bulan target** berdasarkan kondisi cuaca, kepadatan, dan kasus bulan-bulan sebelumnya.")
    kec = data.groupby("kecamatan")[["kepadatan", "penduduk"]].first()

    with st.container(border=True):
        a, b = st.columns(2)
        nama_kec = a.selectbox("Kecamatan", list(kec.index))
        bulan = BULAN.index(b.selectbox("Bulan target", BULAN)) + 1

        with st.form("simulasi", border=False):
            st.markdown("##### 🌤️ Parameter Cuaca Bulan Lalu")
            a, b, c = st.columns(3)
            hujan = a.number_input("Curah hujan bulan lalu (mm)", 0.0, 1500.0, float(round(data.curah_hujan_mm.median())), 10.0)
            suhu = b.number_input("Suhu rata-rata bulan lalu (°C)", 20.0, 35.0, float(round(data.suhu_c.median(), 1)), 0.1)
            rh = c.number_input("Kelembapan bulan lalu (%)", 40.0, 100.0, float(round(data.kelembapan_pct.median())), 1.0)

            st.markdown("##### 🏘️ Demografi & Histori Kasus DBD")
            a2, b2, c2 = st.columns(3)
            kepadatan = a2.number_input("Kepadatan penduduk (jiwa/km²)", 1.0, 5000.0,
                                        float(kec.kepadatan[nama_kec]), 1.0, key=f"padat_{nama_kec}")
            k1 = b2.number_input("Kasus DBD 1 bulan lalu", 0, 1000, 3)
            k2 = c2.number_input("Kasus DBD 2 bulan lalu", 0, 1000, 3)

            kirim = st.form_submit_button("🔍 Hitung Prediksi Risiko", type="primary", width="stretch")

    if kirim:
        x = pd.DataFrame([{
            "curah_hujan_mm_lag1": hujan, "suhu_c_lag1": suhu, "kelembapan_pct_lag1": rh,
            "kepadatan": kepadatan,
            "insidensi_lag1": k1 / kec.penduduk[nama_kec] * 1e5,
            "insidensi_lag2": k2 / kec.penduduk[nama_kec] * 1e5,
            "bulan_sin": np.sin(2 * np.pi * bulan / 12), "bulan_cos": np.cos(2 * np.pi * bulan / 12),
            "kecamatan": nama_kec}])
        st.caption(f"Insidensi yang dipakai model: **{x.insidensi_lag1[0]:.1f}** (1 bulan lalu) dan "
                   f"**{x.insidensi_lag2[0]:.1f}** (2 bulan lalu) per 100.000 penduduk.")

        maks = data[data.kecamatan == nama_kec][["kasus_dbd", "kasus_dbd_lag1", "kasus_dbd_lag2"]].max().max()
        if max(k1, k2) > maks:
            st.warning(f"**Hasil tidak dapat diandalkan.** Data {nama_kec} paling banyak mencatat {int(maks)} kasus "
                       "per bulan. Model belum pernah belajar dari angka setinggi isian Anda, sehingga bisa "
                       "menjawab Rendah walaupun kasusnya sangat banyak.", icon="⚠️")

        for kolom, (nama, model) in zip(st.columns(2), MODEL.items()):
            kelas, proba = prediksi(model, x)
            warna_kelas = WARNA[kelas[0]]
            keyakinan = proba[0].max()
            with kolom:
                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div class="risk-card" style="border-left: 6px solid {warna_kelas};">
                            <div style="font-size:0.85rem; opacity:0.75; font-weight:600;">MODEL {nama.upper()}</div>
                            <div style="display:flex; align-items:baseline; justify-content:space-between; margin-top:0.3rem;">
                                <span style="color:{warna_kelas}; font-size:1.9rem; font-weight:800;">{kelas[0]}</span>
                                <span class="risk-pill" style="background:{warna_kelas};">Keyakinan {keyakinan:.1%}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    fig = px.bar(
                        x=KELAS, y=proba[0], color=KELAS, color_discrete_map=WARNA,
                        range_y=[0, 1.15], text=[f"{v:.1%}" for v in proba[0]],
                    )
                    fig.update_traces(textposition="outside")
                    fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Probabilitas")
                    st.plotly_chart(gaya_plot(fig, 310), width="stretch", key=f"proba_{nama}")

        rentang = {"curah_hujan_mm_lag1": "curah hujan", "suhu_c_lag1": "suhu",
                   "kelembapan_pct_lag1": "kelembapan", "kepadatan": "kepadatan"}
        luar = [n for c, n in rentang.items() if not data[c].min() <= x[c][0] <= data[c].max()]
        if luar:
            st.info("Di luar rentang data latih, hasil kurang dapat diandalkan: " + ", ".join(luar), icon="ℹ️")