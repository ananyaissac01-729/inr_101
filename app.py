import streamlit as st
from ultralytics import YOLO
from PIL import Image
from gtts import gTTS
import base64

@st.cache_resource
def load_model():
    return YOLO("runs/classify/runs/currency_visually_impaired/weights/best.pt")

model = load_model()

st.title("💸 Indian Currency Detection")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    with open("temp.jpg", "wb") as f:
        f.write(uploaded_file.getbuffer())

    results = model.predict("temp.jpg", imgsz=224, verbose=False)

    top1      = results[0].probs.top1
    top1_conf = results[0].probs.top1conf.item()
    predicted = results[0].names[top1]

    if top1_conf > 0.92:
        note = predicted
        st.success(f"✅ The note is ₹{note}")
        st.metric("Confidence", f"{top1_conf:.2%}")
    else:
        note = None
        st.error("❌ Not real currency or unclear image")
        st.metric("Confidence", f"{top1_conf:.2%}")

    if note:
        tts = gTTS(f"The detected currency is {note} rupees")
        tts.save("output.mp3")
        with open("output.mp3", "rb") as f:
            audio_bytes = f.read()
        b64 = base64.b64encode(audio_bytes).decode()
        st.markdown(f"""
            <audio autoplay>
            <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
            </audio>""", unsafe_allow_html=True)