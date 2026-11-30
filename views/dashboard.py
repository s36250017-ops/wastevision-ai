import altair as alt
import pandas as pd
import streamlit as st

from wastevision import stats, ui
from wastevision.config import CLASS_COLORS, CLASS_NAMES


def render():
    ui.page_title("Dashboard", "Dihitung hanya dari analisis yang benar-benar dilakukan di aplikasi ini.")
    scope = st.radio("Cakupan data", ["Sesi saya", "Semua pengguna"], horizontal=True)
    frame = stats.load(ui.session_id() if scope == "Sesi saya" else None)
    info = stats.summary(frame)

    a, b, c, d = st.columns(4)
    ui.stat(a, "🖼️", "Gambar dianalisis", info["images"])
    ui.stat(b, "🗑️", "Deteksi sampah", info["objects"], "total kotak tercatat")
    ui.stat(c, "🎬", "Video diproses", info["videos"])
    ui.stat(d, "📷", "Snapshot kamera", info["snapshots"])
    st.caption("Analisis ulang file yang sama dihitung lagi. Untuk video, yang dicatat adalah jumlah "
               "maksimum objek per kelas dalam satu frame, bukan jumlah objek unik. "
               "Frame kamera hanya dicatat saat Anda menyimpan snapshot.")
    if frame.empty:
        st.info("Belum ada aktivitas. Mulai dari menu Image Prediction.")
        return

    data = pd.DataFrame({"Kelas": CLASS_NAMES, "Jumlah": [info["per_class"][n] for n in CLASS_NAMES]})
    color = alt.Color("Kelas:N", legend=None, scale=alt.Scale(
        domain=CLASS_NAMES, range=[CLASS_COLORS[n] for n in CLASS_NAMES]))
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Distribusi kategori sampah")
        st.altair_chart(alt.Chart(data).mark_bar(cornerRadiusEnd=5).encode(
            x=alt.X("Kelas:N", sort=CLASS_NAMES, title=None), y=alt.Y("Jumlah:Q", axis=alt.Axis(tickMinStep=1)),
            color=color, tooltip=["Kelas", "Jumlah"]), width="stretch")
    with right:
        st.subheader("Deteksi per kelas")
        data["Persentase"] = (data["Jumlah"] / max(info["objects"], 1) * 100).round(1)
        st.dataframe(data, hide_index=True, width="stretch")

    st.subheader("Aktivitas harian (WIB)")
    daily = (frame.assign(Tanggal=frame["ts"].dt.strftime("%Y-%m-%d"),
                          Sumber=frame["source"].map(stats.SOURCES))
             .groupby(["Tanggal", "Sumber"]).size().reset_index(name="Analisis"))
    st.altair_chart(alt.Chart(daily).mark_bar().encode(
        x="Tanggal:O", y=alt.Y("Analisis:Q", axis=alt.Axis(tickMinStep=1)), color="Sumber:N",
        tooltip=["Tanggal", "Sumber", "Analisis"]), width="stretch")

    st.subheader("Riwayat terbaru")
    recent = frame.tail(50).iloc[::-1].drop(columns="session_id")
    recent["ts"] = recent["ts"].dt.strftime("%d-%m-%Y %H:%M:%S")
    recent["source"] = recent["source"].map(stats.SOURCES)
    st.dataframe(recent.rename(columns={"ts": "Waktu", "source": "Sumber", "total": "Total"}),
                 hide_index=True, width="stretch")
    st.download_button("Unduh riwayat (CSV)",
                       frame.drop(columns="session_id").to_csv(index=False).encode(),
                       "wastevision_riwayat.csv", "text/csv")
