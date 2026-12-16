import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Multi-Layer Soil Nutrient & Parameter Monitoring System", page_icon="🌱")


@st.cache_resource
def load_bundle():
    return joblib.load("soil_model.joblib")


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("soil_model.joblib not found. Run `python train.py` first.")
    st.stop()

model = bundle["model"]
limits = bundle["feature_limits"]

st.title("🌱 Multi-Layer Soil Nutrient & Parameter Monitoring System")
st.write("Enter the soil readings and pick a crop to check if conditions are ideal.")

crop = st.selectbox("Crop", [c.title() for c in bundle["crops"]]).lower()

col1, col2 = st.columns(2)
with col1:
    n = st.number_input("Nitrogen (N)", 0.0, 300.0, float(limits["N"][0] + limits["N"][1]) / 2)
    p = st.number_input("Phosphorus (P)", 0.0, 300.0, float(limits["P"][0] + limits["P"][1]) / 2)
    k = st.number_input("Potassium (K)", 0.0, 300.0, float(limits["K"][0] + limits["K"][1]) / 2)
with col2:
    temp = st.number_input("Temperature (°C)", -10.0, 60.0, 25.0)
    moisture = st.number_input("Moisture (%)", 0.0, 100.0, 60.0)

if st.button("Predict", type="primary"):
    row = pd.DataFrame([{"N": n, "P": p, "K": k, "temperature": temp,
                         "moisture": moisture, "crop": crop}])
    prob_ideal = float(model.predict_proba(row)[0][1])
    score = round(prob_ideal * 100, 1)

    if prob_ideal >= 0.5:
        st.success(f"✅ IDEAL — Score: {score}/100")
    else:
        st.error(f"❌ NOT IDEAL — Score: {score}/100")
    st.progress(min(int(score), 100))

    with st.expander(f"Typical ideal ranges for {crop.title()} (from training data)"):
        rng = bundle["crop_ranges"][crop]
        st.table(pd.DataFrame(
            {k_: [f"{v[0]:.1f} – {v[1]:.1f}"] for k_, v in rng.items()},
            index=["range"]).T)
