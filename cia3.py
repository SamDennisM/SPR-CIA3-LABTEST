import streamlit as st
import numpy as np
import librosa
import sounddevice as sd
from scipy.signal import lfilter
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt


# ========================================================
#            🔥 CUSTOM PREMIUM GLASSMORPHIC CSS
# ========================================================
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

/* Gradient header */
.header-title {
    font-size: 44px !important;
    font-weight: 700;
    background: linear-gradient(90deg, #0072ff, #00c6ff);
    -webkit-background-clip: text;
    color: transparent;
    text-align: center;
    margin-bottom: -10px;
}

.sub-title {
    text-align: center;
    color: #6c757d;
    margin-bottom: 30px;
    font-size: 18px;
}

/* Glassmorphic card */
.card {
    padding: 22px;
    border-radius: 18px;
    background: rgba(255, 255, 255, 0.30);
    box-shadow: 0 8px 24px rgba(0,0,0,0.12);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.35);
    margin-bottom: 25px;
}

/* Animated buttons */
.stButton button {
    border-radius: 10px;
    background: linear-gradient(90deg, #0072ff, #00c6ff);
    border: none;
    color: white;
    font-weight: 600;
    padding: 8px 20px;
    transition: 0.3s;
}

.stButton button:hover {
    transform: scale(1.06);
    box-shadow: 0px 6px 18px rgba(0, 153, 255, 0.4);
}

/* Hide default Streamlit footer */
footer {visibility: hidden;}

</style>
""", unsafe_allow_html=True)


# ========================================================
#                  APP HEADER
# ========================================================
st.markdown('<div class="header-title">🎧 LPC Speech Processing Lab</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Record → LPC → Reconstruct → Normalize → Visualize</div>', unsafe_allow_html=True)

st.sidebar.title("📌 Navigation")
selection = st.sidebar.radio("Go to:", [
    "🎙️ Record Audio",
    "🎚️ LPC Reconstruction",
    "📉 Calculate MSE",
    "📊 Normalize & Align",
    "📘 LPC Explanation"
])


# ========================================================
# SESSION VARIABLES
# ========================================================
if "audio" not in st.session_state:
    st.session_state.audio = None
if "reconstructed" not in st.session_state:
    st.session_state.reconstructed = None
if "normalized" not in st.session_state:
    st.session_state.normalized = None


# ========================================================
# 🎙️ TAB 1 — RECORD AUDIO
# ========================================================
if selection == "🎙️ Record Audio":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🎤 Record Your Speech")

    duration = st.slider("Recording duration (seconds)", 1, 5, 3)

    if st.button("🎙️ Start Recording"):
        st.info("Recording... Speak now!")
        audio = sd.rec(int(duration * 16000), samplerate=16000, channels=1)
        sd.wait()
        audio = audio.flatten()

        st.session_state.audio = audio
        np.save("original.npy", audio)

        st.success("Recording Complete! Audio Saved Below:")

        st.audio(audio, sample_rate=16000)

    elif st.session_state.audio is not None:
        st.audio(st.session_state.audio, sample_rate=16000)

    st.markdown('</div>', unsafe_allow_html=True)


# ========================================================
# 🎚️ TAB 2 — LPC RECONSTRUCTION
# ========================================================
elif selection == "🎚️ LPC Reconstruction":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🧮 LPC Extraction & Signal Reconstruction")

    if st.session_state.audio is None:
        st.warning("Please record audio first!")
    else:
        order = st.slider("Select LPC order", 5, 20, 10)

        if st.button("⚡ Run LPC"):
            audio = st.session_state.audio
            lpc = librosa.lpc(y=audio, order=order)

            reconstructed = lfilter([0] + -1 * lpc[1:], [1], audio)
            st.session_state.reconstructed = reconstructed

            np.save("reconstructed.npy", reconstructed)

            st.success("LPC Reconstruction Completed!")

            st.audio(reconstructed, sample_rate=16000)

    st.markdown('</div>', unsafe_allow_html=True)


# ========================================================
# 📉 TAB 3 — MSE CALCULATION
# ========================================================
elif selection == "📉 Calculate MSE":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📉 Mean Squared Error")

    if st.session_state.reconstructed is None:
        st.warning("Run LPC first.")
    else:
        audio = np.load("original.npy")
        reconstructed = np.load("reconstructed.npy")

        mse = mean_squared_error(audio, reconstructed)

        st.metric("MSE between original & reconstructed", f"{mse:.6f}")

    st.markdown('</div>', unsafe_allow_html=True)


# ========================================================
# 📊 TAB 4 — NORMALIZATION + ALIGNMENT PLOT
# ========================================================
elif selection == "📊 Normalize & Align":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📊 Linear Time Normalization")

    if st.session_state.reconstructed is None:
        st.warning("Run LPC first.")
    else:
        reference = np.load("original.npy")
        test = np.load("reconstructed.npy")

        ratio = len(test) / len(reference)
        normalized = librosa.effects.time_stretch(test, rate=ratio)

        st.session_state.normalized = normalized
        np.save("normalized.npy", normalized)

        st.success("Normalization completed!")

        # --------------------
        # Plot Waveforms
        # --------------------
        st.write("### 📈 Alignment Visualization")

        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(reference[:2000], label="Reference")
        ax.plot(normalized[:2000], alpha=0.7, label="Normalized")
        ax.set_title("Reference vs Normalized Signal")
        ax.legend()

        st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)



# ========================================================
# 📘 TAB 5 — EXPLANATION
# ========================================================
elif selection == "📘 LPC Explanation":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📘 LPC Lossy/Lossless + Advantages")

    st.write("""
### 🔍 Is LPC Lossy or Lossless?
**LPC is a LOSSY method** because it models the signal with limited predictor coefficients, causing loss of fine spectral details.

---

### 🚀 Why LPC is Great for Low-Bandwidth Communication

- Only LPC coefficients are transmitted (not full audio)
- Extremely low bandwidth requirement  
- Robust even if some coefficients are corrupted  
- Preserves human speech intelligibility  
- Used in VoIP, GSM codecs, and compression algorithms

---

""")

    st.markdown('</div>', unsafe_allow_html=True)
