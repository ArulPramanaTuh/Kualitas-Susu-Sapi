import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Skrining Kualitas Susu Sapi",
    page_icon="🥛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Kustom untuk tampilan yang lebih rapi
st.markdown("""
    <style>
    .main-title { font-size: 2.2rem; color: #1f4e79; font-weight: bold; margin-bottom: 0.2rem; }
    .sub-title { font-size: 1.0rem; color: #555; margin-bottom: 1.5rem; }
    .result-box { padding: 1.2rem; border-radius: 0.8rem; margin-top: 1rem; }
    .result-high { background-color: #d4edda; border-left: 8px solid #28a745; }
    .result-medium { background-color: #fff3cd; border-left: 8px solid #ffc107; }
    .result-low { background-color: #f8d7da; border-left: 8px solid #dc3545; }
    .footer { text-align: center; color: #888; font-size: 0.85rem; margin-top: 3rem; }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD MODEL (CACHED)
# ============================================================
@st.cache_resource
def load_model():
    return joblib.load("best_rf_model.pkl")

try:
    model = load_model()
    explainer = shap.TreeExplainer(model)
except Exception as e:
    st.error(f"⚠️ Model tidak dapat dimuat. Pastikan file 'best_rf_model.pkl' ada di folder ini. Error: {e}")
    st.stop()

# ============================================================
# HEADER
# ============================================================
st.markdown('<div class="main-title">🥛 Skrining Kualitas Susu Sapi</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Alat bantu skrining awal berbasis Random Forest dan SHAP untuk mendukung pengendalian mutu susu di sentra produksi Kabupaten Jember</div>', unsafe_allow_html=True)
st.info("ℹ️ **Alat skrining awal** — bukan pengganti uji laboratorium SNI 3141:2024. Model dilatih pada dataset proksi publik; validasi dengan data primer Jember direkomendasikan sebelum penggunaan operasional.")

# ============================================================
# SIDEBAR — INPUT PARAMETER
# ============================================================
st.sidebar.header("📥 Input Parameter Susu")
st.sidebar.markdown("Masukkan nilai parameter fisika-kimia susu yang diukur:")

pH = st.sidebar.slider("pH Susu", min_value=3.0, max_value=9.5, value=6.6, step=0.1, help="pH normal susu sapi segar: 6,3–6,8.")
temprature = st.sidebar.slider("Suhu Susu (°C)", min_value=34, max_value=90, value=37, step=1, help="Suhu rendah pasca-pemerahan mendukung mutu. Suhu tinggi mempercepat kerusakan.")
taste = st.sidebar.selectbox("Rasa (Taste)", options=[(1, "Good (Normal)"), (0, "Bad (Tidak Normal)")], format_func=lambda x: x[1])[0]
odor = st.sidebar.selectbox("Bau (Odor)", options=[(1, "Good (Khas Susu)"), (0, "Bad (Tidak Normal)")], format_func=lambda x: x[1])[0]
fat = st.sidebar.selectbox("Kadar Lemak (Fat)", options=[(1, "High"), (0, "Low")], format_func=lambda x: x[1])[0]
turbidity = st.sidebar.selectbox("Kekeruhan (Turbidity)", options=[(1, "High"), (0, "Low")], format_func=lambda x: x[1])[0]
colour = st.sidebar.slider("Warna (Colour)", min_value=240, max_value=255, value=254, step=1)

# ============================================================
# MAIN AREA — HASIL PREDIKSI
# ============================================================
col1, col2 = st.columns([1, 1])

input_df = pd.DataFrame([{
    'pH': pH, 'Temprature': temprature, 'Taste': taste, 'Odor': odor, 
    'Fat': fat, 'Turbidity': turbidity, 'Colour': colour
}])

# PENTING: Urutan mapping sesuai hasil LabelEncoder alfabetis dari Bab IV
CLASS_NAMES = ['High', 'Low', 'Medium'] 

with col1:
    st.subheader("📊 Parameter yang Dimasukkan")
    st.dataframe(input_df.T.rename(columns={0: 'Nilai'}), use_container_width=True)

with col2:
    st.subheader("🎯 Hasil Prediksi")
    
    # Prediksi
    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]
    predicted_class = CLASS_NAMES[prediction]
    confidence = proba[prediction]

    # Tampilan Box Warna
    if predicted_class == 'High':
        st.markdown(f'<div class="result-box result-high"><h3 style="color:#155724; margin:0;">✅ Kualitas: {predicted_class}</h3><p style="margin:0.5rem 0 0 0; color:#155724;">Keyakinan model: <b>{confidence:.2%}</b><br>Susu layak untuk dikirim ke koperasi/industri.</p></div>', unsafe_allow_html=True)
    elif predicted_class == 'Medium':
        st.markdown(f'<div class="result-box result-medium"><h3 style="color:#856404; margin:0;">⚠️ Kualitas: {predicted_class}</h3><p style="margin:0.5rem 0 0 0; color:#856404;">Keyakinan model: <b>{confidence:.2%}</b><br>Susu perlu perhatian sebelum dikirim.</p></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="result-box result-low"><h3 style="color:#721c24; margin:0;">❌ Kualitas: {predicted_class}</h3><p style="margin:0.5rem 0 0 0; color:#721c24;">Keyakinan model: <b>{confidence:.2%}</b><br>Susu berisiko tidak layak. Perlu pemeriksaan ulang.</p></div>', unsafe_allow_html=True)

    # Probabilitas
    st.markdown("**Probabilitas per kelas:**")
    proba_df = pd.DataFrame({'Kelas': CLASS_NAMES, 'Probabilitas': [f'{p:.2%}' for p in proba]})
    st.dataframe(proba_df, use_container_width=True, hide_index=True)

# ============================================================
# SECTION — PENJELASAN SHAP
# ============================================================
st.markdown("---")
st.subheader("🔍 Mengapa Model Memilih Kelas Ini?")
st.markdown("Penjelasan berbasis **SHAP** menunjukkan kontribusi setiap parameter terhadap prediksi sampel ini. Batang **positif (hijau)** mendorong prediksi ke kelas tersebut, batang **negatif (merah)** menariknya menjauh.")

try:
    shap_values = explainer.shap_values(input_df)
    
    # Penanganan format SHAP untuk Scikit-learn versi baru
    if isinstance(shap_values, list):
        shap_for_class = shap_values[prediction][0]
    elif len(shap_values.shape) == 3: # Shape: (samples, features, classes)
        shap_for_class = shap_values[0, :, prediction]
    else:
        shap_for_class = shap_values[0]

    # Plot Waterfall manual menggunakan Bar Chart
    fig, ax = plt.subplots(figsize=(8, 4))
    features = input_df.columns.tolist()
    colors = ['#28a745' if v > 0 else '#dc3545' for v in shap_for_class]
    
    ax.barh(features, shap_for_class, color=colors, edgecolor='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel(f'Kontribusi SHAP terhadap prediksi kelas {predicted_class}')
    ax.set_title(f'Kontribusi Fitur untuk Prediksi: {predicted_class}')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

    # Tabel Interpretasi
    st.markdown("**Interpretasi kontribusi fitur:**")
    contrib_df = pd.DataFrame({
        'Fitur': features,
        'Nilai Input': input_df.iloc[0].values,
        'Kontribusi SHAP': np.round(shap_for_class, 4),
        'Arah': ['Mendorong ke ' + predicted_class if v > 0 else 'Menjauh dari ' + predicted_class for v in shap_for_class]
    }).sort_values('Kontribusi SHAP', key=abs, ascending=False)
    st.dataframe(contrib_df, use_container_width=True, hide_index=True)

except Exception as e:
    st.warning(f"Penjelasan SHAP tidak dapat ditampilkan: {e}")

# ============================================================
# SECTION — REKOMENDASI TINDAK LANJUT
# ============================================================
st.markdown("---")
st.subheader("💡 Rekomendasi Tindak Lanjut")
if predicted_class == 'High':
    st.success("✅ **Susu dinilai layak.** Pastikan rantai dingin tetap terjaga hingga penerimaan di koperasi. Parameter suhu adalah kunci — pertahankan suhu rendah pasca-pemerahan.")
elif predicted_class == 'Medium':
    st.warning("⚠️ **Susu perlu perhatian.** Periksa parameter dengan kontribusi negatif terbesar di tabel atas. Prioritaskan perbaikan pada:\n- **Suhu**: pastikan pendinginan segera setelah pemerahan\n- **Kebersihan**: jaga bau dan rasa tetap normal")
else:
    st.error("❌ **Susu berisiko tidak layak.** Lakukan pemeriksaan ulang di laboratorium sebelum dikirim. Faktor utama yang perlu diperbaiki adalah parameter dengan kontribusi negatif terbesar di tabel atas (terutama suhu).")

st.caption("⚠️ **Penting:** Hasil ini adalah skrining awal berbasis model statistik. Keputusan akhir tetap harus mengacu pada uji laboratorium sesuai SNI 3141:2024.")

# ============================================================
# SECTION — TENTANG MODEL
# ============================================================
with st.expander("ℹ️ Tentang Model & Dataset"):
    st.markdown("""
    **Model:** Random Forest Classifier (hasil hyperparameter tuning Bab V)
    
    **Dataset pelatihan:** Milk Quality Dataset (Kaggle), 1.059 sampel (83 data unik setelah deduplikasi), 7 fitur.
    
    **Keterbatasan:**
    - Dataset adalah **data proksi publik**, **bukan** data primer dari Kabupaten Jember.
    - Model diposisikan sebagai **alat skrining awal**, bukan pengganti uji laboratorium SNI.
    - Validasi dengan data primer Jember direkomendasikan sebagai penelitian lanjutan.
    """)

st.markdown("---")
st.markdown('<div class="footer">Projek Akhir Semester — Data Science | Klasifikasi Kualitas Susu Sapi | Universitas Jember 2026</div>', unsafe_allow_html=True)