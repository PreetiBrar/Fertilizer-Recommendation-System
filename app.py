import streamlit as st
import pickle
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Fertilizer Recommendation System",
    page_icon="🌱",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("fertilizer_model.pkl", "rb"))
soil_encoder = pickle.load(open("soil_encoder.pkl", "rb"))
crop_encoder = pickle.load(open("crop_encoder.pkl", "rb"))
fertilizer_encoder = pickle.load(open("fertilizer_encoder.pkl", "rb"))

# ---------------- HEADER ----------------
st.markdown("""
<h1 style='text-align:center; color:#2E8B57;'>
🌱 Fertilizer Recommendation System
</h1>

<h4 style='text-align:center; color:gray;'>
AI Powered Fertilizer Recommendation using Machine Learning
</h4>

<hr>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("📌 Project Information")

    st.success("Machine Learning Project")

    st.write("### Model Used")
    st.write("Random Forest Classifier")

    st.write("### Accuracy")
    st.write("95%")

    st.write("### Developed By")
    st.write("👩‍💻 Preeti Brar")

    st.write("---")
    st.info("Enter the soil and crop details to get the recommended fertilizer.")

# ---------------- INPUT SECTION ----------------

st.subheader("🌾 Enter Soil & Crop Details")

col1, col2 = st.columns(2)

with col1:

    temperature = st.number_input(
        "🌡 Temperature",
        min_value=0,
        max_value=100,
        value=25
    )

    humidity = st.number_input(
        "💧 Humidity",
        min_value=0,
        max_value=100,
        value=50
    )

    moisture = st.number_input(
        "🌱 Moisture",
        min_value=0,
        max_value=100,
        value=40
    )

    soil = st.selectbox(
        "🌍 Soil Type",
        soil_encoder.classes_
    )

with col2:

    crop = st.selectbox(
        "🌾 Crop Type",
        crop_encoder.classes_
    )

    nitrogen = st.number_input(
        "🧪 Nitrogen",
        min_value=0,
        max_value=100,
        value=20
    )

    potassium = st.number_input(
        "🧪 Potassium",
        min_value=0,
        max_value=100,
        value=20
    )

    phosphorous = st.number_input(
        "🧪 Phosphorous",
        min_value=0,
        max_value=100,
        value=20
    )

st.write("")

# ---------------- BUTTON ----------------

if st.button("🚀 Recommend Fertilizer", use_container_width=True):

    soil_encoded = soil_encoder.transform([soil])[0]
    crop_encoded = crop_encoder.transform([crop])[0]

    input_data = pd.DataFrame([{
        "Temparature": temperature,
        "Humidity ": humidity,
        "Moisture": moisture,
        "Soil Type": soil_encoded,
        "Crop Type": crop_encoded,
        "Nitrogen": nitrogen,
        "Potassium": potassium,
        "Phosphorous": phosphorous
    }])

    prediction = model.predict(input_data)
    fertilizer = fertilizer_encoder.inverse_transform(prediction)[0]

    st.success("✅ Prediction Completed Successfully!")

    st.markdown("## 🌿 Recommended Fertilizer")

    st.info(f"### 🌱 {fertilizer}")

    st.write(
        "This fertilizer is the most suitable according to the "
        "entered soil nutrients and crop details."
    )

    st.balloons()
# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    "<center>🌱 Developed by <b>Preeti Brar</b> | B.Tech CSE (AI & ML)</center>",
    unsafe_allow_html=True
)