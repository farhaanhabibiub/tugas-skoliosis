# Klasifikasi foto punggung

Demo akademik untuk menguji model HOG + SVM dari notebook. Pengguna memilih foto JPG/PNG atau mengambil satu foto lewat kamera browser, lalu menekan **Analisis foto**. Aplikasi menjalankan ekstraksi fitur dan model di server serta menampilkan kelas prediksi sesuai label dataset.

## Jalankan di Windows

Ekstrak ZIP, buka PowerShell di folder yang berisi `app.py`, lalu jalankan perintah berikut dengan Python 3.13.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka [http://localhost:8501](http://localhost:8501) jika browser belum terbuka. Untuk mencoba mode kamera, izinkan akses kamera saat diminta.

## Publikasikan melalui Streamlit Community Cloud

1. Buat repositori GitHub publik. Masukkan isi folder paket ke root repositori, termasuk folder `.streamlit`.
2. Buka [Streamlit Community Cloud](https://share.streamlit.io) dan pilih **Create app**. Pilih repositori dan branch yang berisi file aplikasi, lalu isi **Main file path** dengan `app.py`.
3. Di **Advanced settings**, pilih Python 3.13, lalu klik **Deploy**.
4. Buka tautan `streamlit.app` hasil deploy. Uji dengan tab privat dan ponsel untuk memastikan akses publik dan izin kamera berfungsi.

[Panduan deploy Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Isi paket

| File | Fungsi |
| --- | --- |
| `app.py` | Antarmuka kamera, unggahan foto, dan hasil prediksi |
| `scoliosis_photo.py` | Praproses yang sama dengan notebook, fitur HOG, dan fungsi prediksi |
| `svm_foto_punggung.joblib` | Model SVM standar yang diekspor dari Colab |
| `requirements.txt` | Dependensi untuk menjalankan aplikasi |
| `.streamlit/config.toml` | Tema dan batas ukuran unggahan sebesar 12 MB |

Foto peserta tidak disertakan dalam repositori. Foto input diproses di memori oleh aplikasi. Hasil mengikuti label dataset komunitas dan digunakan untuk demonstrasi akademik.

Dataset pelatihan berasal dari [Scoliosis Scan Alpha v1](https://universe.roboflow.com/adelios-workspace/scoliosis-scan-alpha/dataset/1) oleh Adelios Workspace.
