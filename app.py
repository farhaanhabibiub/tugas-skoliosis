from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from scoliosis_photo import predict_photo


MODEL_PATH = Path(__file__).with_name("svm_foto_punggung.joblib")
MAX_PIXELS = 30_000_000


def show_prediction(payload):
    try:
        with Image.open(BytesIO(payload), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > MAX_PIXELS:
                st.error("Resolusi melebihi 30 megapiksel. Perkecil foto lalu coba lagi.")
                return

        with st.spinner("Menganalisis foto…"):
            label = predict_photo(payload, MODEL_PATH)
    except FileNotFoundError:
        st.error("File model belum tersedia di folder aplikasi.")
    except (OSError, Image.DecompressionBombError):
        st.error("Foto gagal dibaca. Coba gunakan foto JPG atau PNG lain.")
    except (ValueError, KeyError):
        st.error("Analisis gagal karena foto atau model tidak sesuai.")
    else:
        st.info(f"**Kelas prediksi eksperimen**  \n{label}", icon=":material/analytics:")


st.set_page_config(
    page_title="Klasifikasi foto punggung",
    page_icon=":material/photo_camera:",
    layout="wide",
)
st.html("""
<style>
  .stMainBlockContainer { max-width: 72rem; padding-top: 3.5rem; }
  @media (max-width: 640px) {
    .stMainBlockContainer { padding-top: 2rem; }
  }
</style>
""")
st.title("Klasifikasi foto punggung")
st.write("Uji model HOG + SVM dengan satu foto dari kamera atau perangkatmu.")

input_column, info_column = st.columns([5, 3], gap="medium")
with input_column:
    with st.container(border=True):
        st.subheader("Foto untuk dianalisis")
        source = st.radio("Sumber foto", ["Unggah foto", "Kamera"], horizontal=True)
        if source == "Kamera":
            photo = st.camera_input("Ambil satu foto dari belakang")
        else:
            photo = st.file_uploader("Pilih foto JPG atau PNG", type=["jpg", "jpeg", "png"])

        st.caption("Foto dikirim ke server demo untuk diproses. Gunakan foto yang kamu punya izin untuk pakai.")
        if st.button("Analisis foto", type="primary", width="stretch", disabled=photo is None):
            show_prediction(photo.getvalue())

with info_column:
    with st.container(border=True):
        st.subheader("Cara mengambil foto")
        st.markdown(
            "1. Subjek berdiri tegak membelakangi kamera.\n"
            "2. Pastikan kedua bahu dan pinggang terlihat.\n"
            "3. Gunakan cahaya merata dan ambil foto lurus dari belakang."
        )

    with st.container(border=True):
        st.subheader("Evaluasi model")
        st.markdown(
            "**75,2%** balanced accuracy  \n"
            "**65,6%** recall kelas Scoliosis"
        )
        st.caption(
            "Validasi silang 5-fold pada 65 foto berlabel dari dataset komunitas. "
            "Prediksi ditujukan untuk demonstrasi akademik."
        )
