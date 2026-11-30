"""Panduan pemilahan sampah + helper unduhan hasil deteksi.

Modul ini berdiri sendiri: tidak mengubah model maupun logika deteksi.
"""
from __future__ import annotations

import io

import streamlit as st

# Isi panduan bersifat umum. Aturan pengelolaan sampah di tiap daerah
# bisa berbeda, jadi pengguna diminta menyesuaikan dengan aturan setempat.
WASTE_GUIDE: dict[str, dict] = {
    "plastic": {
        "label": "Plastic (Plastik)",
        "icon": "🧴",
        "kategori": "Anorganik, bisa didaur ulang",
        "tong": "Tong anorganik / daur ulang",
        "tips": [
            "Kosongkan dan bilas wadah dari sisa makanan atau minuman.",
            "Lepas tutup dan label jika memungkinkan.",
            "Pipihkan botol agar hemat tempat.",
            "Plastik kresek dan kemasan multilayer (sachet) sering sulit didaur ulang; kurangi pemakaiannya.",
        ],
    },
    "paper": {
        "label": "Paper (Kertas)",
        "icon": "📄",
        "kategori": "Anorganik, bisa didaur ulang",
        "tong": "Tong kertas / daur ulang",
        "tips": [
            "Jaga kertas tetap kering dan bersih.",
            "Kertas yang berminyak atau sangat kotor (misalnya bungkus makanan) biasanya tidak bisa didaur ulang.",
            "Kertas bekas bisa dipakai ulang sebagai kertas coret-coretan.",
        ],
    },
    "cardboard": {
        "label": "Cardboard (Kardus)",
        "icon": "📦",
        "kategori": "Anorganik, bisa didaur ulang",
        "tong": "Tong kertas / daur ulang",
        "tips": [
            "Lipat dan pipihkan kardus.",
            "Lepas lakban dan plastik pembungkus.",
            "Jaga agar tidak basah karena kardus basah sulit didaur ulang.",
            "Kardus yang masih bagus bisa dipakai ulang untuk menyimpan barang.",
        ],
    },
    "glass": {
        "label": "Glass (Kaca)",
        "icon": "🫙",
        "kategori": "Anorganik, bisa didaur ulang",
        "tong": "Tong kaca / anorganik",
        "tips": [
            "Bilas botol atau toples sebelum dibuang.",
            "Bungkus pecahan kaca dengan kertas tebal atau kardus dan beri tanda agar petugas kebersihan tidak terluka.",
            "Botol kaca utuh sebaiknya disetor ke pengepul atau bank sampah.",
        ],
    },
    "metal": {
        "label": "Metal (Logam)",
        "icon": "🥫",
        "kategori": "Anorganik, bisa didaur ulang",
        "tong": "Tong logam / anorganik",
        "tips": [
            "Kosongkan dan bilas kaleng.",
            "Kaleng bisa dipipihkan agar hemat tempat.",
            "Logam punya nilai jual di pengepul atau bank sampah.",
            "Hati-hati dengan tepi kaleng yang tajam.",
        ],
    },
    "organic": {
        "label": "Organic (Organik)",
        "icon": "🍂",
        "kategori": "Organik, mudah terurai",
        "tong": "Tong organik / bahan kompos",
        "tips": [
            "Pisahkan dari sampah anorganik agar tidak mengotori bahan daur ulang.",
            "Bisa diolah menjadi kompos atau pakan maggot.",
            "Tiriskan sisa cairan agar tidak berbau.",
        ],
    },
}

_DISCLAIMER = (
    "Panduan ini bersifat umum. Aturan pemilahan dan fasilitas daur ulang "
    "berbeda di tiap daerah, jadi sesuaikan dengan ketentuan setempat."
)


def _normalize(name: str) -> str:
    """Samakan nama kelas (huruf besar/kecil, spasi) agar mudah dicocokkan."""
    return str(name).strip().lower().replace("_", " ")


def get_guide(class_name: str) -> dict | None:
    """Ambil panduan untuk satu kelas. Mengembalikan None jika tidak dikenal."""
    key = _normalize(class_name)
    if key in WASTE_GUIDE:
        return WASTE_GUIDE[key]
    # Jaga-jaga jika dataset memakai nama "biodegradable" untuk organik
    if key == "biodegradable":
        return WASTE_GUIDE["organic"]
    return None


def render_waste_guide(class_names) -> None:
    """Tampilkan kartu panduan untuk setiap kelas unik yang terdeteksi."""
    unique_names: list[str] = []
    for name in class_names:
        if _normalize(name) not in [_normalize(n) for n in unique_names]:
            unique_names.append(name)

    if not unique_names:
        return

    st.subheader("♻️ Panduan Pemilahan")
    for name in unique_names:
        guide = get_guide(name)
        with st.container(border=True):
            if guide is None:
                st.markdown(f"**{name}**")
                st.caption("Belum ada panduan untuk kategori ini.")
                continue
            st.markdown(f"### {guide['icon']} {guide['label']}")
            st.markdown(f"**Kategori:** {guide['kategori']}")
            st.markdown(f"**Buang ke:** {guide['tong']}")
            st.markdown("**Tips:**")
            for tip in guide["tips"]:
                st.markdown(f"- {tip}")
    st.caption(_DISCLAIMER)


def image_to_png_bytes(image, is_bgr: bool = True) -> bytes:
    """Ubah gambar hasil deteksi (array NumPy atau PIL) menjadi bytes PNG."""
    from PIL import Image
    import numpy as np

    if isinstance(image, Image.Image):
        pil_img = image
    else:
        arr = np.asarray(image)
        if is_bgr and arr.ndim == 3 and arr.shape[2] == 3:
            arr = arr[:, :, ::-1]  # BGR -> RGB
        pil_img = Image.fromarray(arr)

    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return buffer.getvalue()


def dataframe_to_csv_bytes(df) -> bytes:
    """Ubah tabel prediksi menjadi CSV (utf-8-sig agar rapi di Excel)."""
    return df.to_csv(index=False).encode("utf-8-sig")