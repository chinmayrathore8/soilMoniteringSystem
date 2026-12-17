import json
import urllib.request

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Multi-Layer Soil Nutrient & Parameter Monitoring System", page_icon="🌱")


@st.cache_resource
def load_bundle():
    return joblib.load("soil_model.joblib")


def bridge_get(base, path="/reading"):
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=2) as r:
        return json.loads(r.read())


def predict_and_show(temp, moisture, crop):
    model = load_bundle()["model"]
    row = pd.DataFrame([{"temperature": temp, "moisture": moisture, "crop": crop}])
    prob_ideal = float(model.predict_proba(row)[0][1])
    score = round(prob_ideal * 100, 1)
    if prob_ideal >= 0.5:
        st.success(f"✅ IDEAL — Score: {score}/100")
    else:
        st.error(f"❌ NOT IDEAL — Score: {score}/100")
    st.progress(min(int(score), 100))


@st.fragment(run_every=2)  # re-runs only this block every 2 seconds
def live_panel(base, crop, dry, wet):
    try:
        data = bridge_get(base)
    except Exception:
        st.error("Can't reach the bridge. In a terminal, run:  python bridge.py COM5")
        return
    if data["paused"]:
        st.info("Port released (paused). Click 'Reconnect to Arduino' in the sidebar when done uploading.")
        return
    if data["error"]:
        st.error(f"Bridge can't open the Arduino port: {data['error']}")
        return
    if data["temp"] is None:
        st.info("Waiting for the first reading from the Arduino...")
        return
    if data["age"] is not None and data["age"] > 10:
        st.warning(f"No new data for {data['age']:.0f} s - is the Arduino still sending?")

    if data["raw"] is not None:   # convert raw sensor value to 0-100 %
        moisture = (dry - data["raw"]) * 100.0 / (dry - wet)
        moisture = max(0.0, min(100.0, moisture))
    else:
        moisture = data["pct"]

    c1, c2 = st.columns(2)
    c1.metric("Temperature (°C)", f"{data['temp']:.1f}")
    c2.metric("Moisture (%)", f"{moisture:.1f}")
    if data["raw"] is not None:
        st.caption(f"Raw sensor value: {data['raw']}  (use this to set the dry/wet values in the sidebar)")
    predict_and_show(data["temp"], moisture, crop)


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("soil_model.joblib not found. Run `python train.py` first.")
    st.stop()

st.title("🌱 Multi-Layer Soil Nutrient & Parameter Monitoring System")
st.write("Live soil temperature and moisture readings from the Arduino, plus a crop suitability score.")

with st.sidebar:
    st.header("Arduino sensor")
    live = st.toggle("Live mode (read from Arduino)", value=False)
    base = st.text_input("Bridge address", "http://127.0.0.1:8765",
                         help="The bridge.py program you start with: python bridge.py COM5")
    c1, c2 = st.columns(2)
    if c1.button("Release port"):
        try:
            bridge_get(base, "/pause")
            st.success("Port released - you can upload now")
        except Exception:
            st.error("Bridge not reachable")
    if c2.button("Reconnect"):
        try:
            bridge_get(base, "/resume")
            st.success("Reconnecting...")
        except Exception:
            st.error("Bridge not reachable")
    st.subheader("Moisture calibration")
    dry = st.number_input("Raw value in DRY air", 0, 1023, 520)
    wet = st.number_input("Raw value in WATER", 0, 1023, 260)
    st.caption("Placeholders - hold the probe in air, then in water, watch the 'Raw sensor value' "
               "on the page and type those numbers here.")

if dry == wet:
    st.sidebar.error("Dry and wet values must be different.")
    st.stop()

crop = st.selectbox("Crop", [c.title() for c in bundle["crops"]]).lower()

if live:
    live_panel(base, crop, dry, wet)
else:
    temp = st.number_input("Temperature (°C)", -10.0, 60.0, 25.0)
    moisture = st.number_input("Moisture (%)", 0.0, 100.0, 60.0)
    if st.button("Predict", type="primary"):
        predict_and_show(temp, moisture, crop)

with st.expander(f"Typical ideal ranges for {crop.title()} (from training data)"):
    rng = bundle["crop_ranges"][crop]
    st.table(pd.DataFrame({k: [f"{v[0]:.1f} – {v[1]:.1f}"] for k, v in rng.items()},
                          index=["range"]).T)
