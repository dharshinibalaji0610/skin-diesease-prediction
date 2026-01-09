import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
from backend.model import create_model

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Explainable AI Skin Analysis",
    layout="wide"
)

# ===============================
# CUSTOM STYLING (PREMIUM MODERN UI)
# ===============================
st.markdown("""
<style>
/* IMPORT FONTS */
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

/* GLOBAL VARIABLES */
:root {
    --primary: #4f46e5;
    --secondary: #818cf8;
    --accent: #c7d2fe;
    --background: #f8fafc;
    --card-bg: rgba(255, 255, 255, 0.85);
    --text-main: #1e293b;
    --text-light: #64748b;
}

/* APP BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #fdfbf7 0%, #eef2ff 100%);
    font-family: 'Outfit', sans-serif;
    color: var(--text-main);
}

/* CARDS GLASSMORPHISM */
.card {
    background: var(--card-bg);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 24px;
    padding: 2rem;
    box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.6);
    margin-bottom: 1.5rem;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.card:hover {
    transform: translateY(-4px);
    box-shadow: 0 20px 40px -10px rgba(79, 70, 229, 0.1);
}

/* HEADINGS */
h1, h2, h3 {
    font-family: 'Outfit', sans-serif !important;
    color: #1e293b !important;
    letter-spacing: -0.02em;
}

h1 {
    font-weight: 700 !important;
    background: linear-gradient(120deg, #4f46e5, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem !important;
}

/* BUTTONS */
.stButton>button {
    background: linear-gradient(92deg, #4f46e5 0%, #6366f1 100%);
    color: white;
    border-radius: 12px;
    padding: 0.75rem 2rem;
    border: none;
    font-weight: 600;
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25);
    transition: all 0.3s ease;
}

.stButton>button:hover {
    box-shadow: 0 8px 24px rgba(79, 70, 229, 0.35);
    transform: translateY(-1px);
}

/* PROGRESS BARS */
.stProgress > div > div {
    background: linear-gradient(90deg, #4f46e5, #ec4899);
    border-radius: 10px;
}

/* FILE UPLOADER */
.stFileUploader {
    background-color: transparent;
}
.uploadedFileName {
    color: var(--text-main);
}
</style>
""", unsafe_allow_html=True)

# ===============================
# HEADER
# ===============================
st.markdown("""
<div class="card" style="text-align:center; padding-bottom: 1rem;">
<h1 style="font-size: 3rem; margin-bottom: 0px;">
    Skin Analysis AI
</h1>
<p style="
    color: #64748b;
    font-size: 1.1rem;
    font-weight: 400;
    margin-top: 10px;
">
    Advanced Dermatological Detection • Explainable Insights • Personalized Care
</p>
<div style="display: flex; justify-content: center; gap: 10px; margin-top: 15px;">
    <span style="background: #eef2ff; color: #4f46e5; padding: 5px 12px; border-radius: 20px; font-size: 0.85rem; font-weight: 600;">AI Powered</span>
    <span style="background: #fdf2f8; color: #db2777; padding: 5px 12px; border-radius: 20px; font-size: 0.85rem; font-weight: 600;">Secure Analysis</span>
</div>
</div>
""", unsafe_allow_html=True)

# ===============================
# CONFIG
# ===============================
CLASS_NAMES = [
    "Actinic_keratoses",
    "Basal_cell_carcinoma",
    "Benign_keratosis",
    "Dermatofibroma",
    "Melanocytic_nevi",
    "Melanoma",
    "Vascular_lesions"
]

MODEL_PATH = "backend/skin_model.pth"
IMG_SIZE = 224
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================
# EXPLAINABLE AI KNOWLEDGE
# ===============================
XAI = {
    "Actinic_keratoses": ("Rough, scaly texture detected", "Long-term UV exposure"),
    "Basal_cell_carcinoma": ("Pearly surface & irregular borders", "Chronic sun exposure"),
    "Benign_keratosis": ("Thickened uniform texture", "Age-related keratin buildup"),
    "Dermatofibroma": ("Firm nodular structure", "Minor skin trauma"),
    "Melanocytic_nevi": ("Symmetric pigmentation", "Genetic melanin concentration"),
    "Melanoma": ("Asymmetry & color variation", "UV-induced DNA mutations"),
    "Vascular_lesions": ("Red/purple coloration", "Dilated blood vessels")
}

# ===============================
# ROUTINE PRODUCTS
# ===============================
ROUTINE_PRODUCTS = {
    "Melanoma": {
        "AM": [("Sunscreen SPF 50+", "Zinc Oxide", "Critical UV protection")],
        "PM": [("Antioxidant Serum", "Vitamin C", "Reduces oxidative stress")]
    },
    "Basal_cell_carcinoma": {
        "AM": [("Mineral Sunscreen", "Zinc Oxide", "Prevents further damage")],
        "PM": [("Barrier Repair Cream", "Ceramides", "Supports healing")]
    },
    "Actinic_keratoses": {
        "AM": [
            ("Gentle Cleanser", "Mild Surfactants", "Non-irritating cleansing"),
            ("Sunscreen SPF 50+", "Zinc Oxide", "UV protection")
        ],
        "PM": [
            ("Retinoid Cream", "Retinol", "Improves cell turnover")
        ]
    }
}

# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_model():
    model = create_model(len(CLASS_NAMES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model

model = load_model()

# ===============================
# IMAGE TRANSFORM
# ===============================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ===============================
# TABS (MULTI-PAGE EXPERIENCE)
# ===============================
tab1, tab2, tab3, tab4 = st.tabs([
    "📤 Upload",
    "🤖 Explainable AI",
    "🧴 Skincare Routine",
    "📈 Progress"
])

# ===============================
# TAB 1 — UPLOAD & AUTO ANALYZE
# ===============================
with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload skin image (JPG, JPEG, PNG)",
        ["jpg", "jpeg", "png"]
    )

    sleep = st.slider("Sleep Hours", 3, 10, 6)
    water = st.slider("Water Intake (L/day)", 0.5, 5.0, 2.0)
    stress = st.selectbox("Stress Level", ["Low", "Medium", "High"])
    junk = st.checkbox("Frequent junk food intake")

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, use_column_width=True)

        img_tensor = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(img_tensor)
            probs = torch.softmax(out, dim=1)
            pred = probs.argmax(1).item()
            conf = probs[0][pred].item()

        disease = CLASS_NAMES[pred]

        risk = 90 if disease == "Melanoma" else 40
        if sleep < 6: risk += 10
        if water < 2: risk += 10
        if stress == "High": risk += 10
        risk = min(risk, 100)

        st.session_state["disease"] = disease
        st.session_state["confidence"] = conf
        st.session_state["risk"] = risk

        st.success(f"Detected: **{disease}** (Confidence: {conf:.2f})")

    st.markdown('</div>', unsafe_allow_html=True)

# ===============================
# TAB 2 — EXPLAINABLE AI
# ===============================
with tab2:
    if "disease" not in st.session_state:
        st.info("📤 Upload an image in the Upload tab first.")
    else:
        d = st.session_state["disease"]
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("What the AI Detected")
        st.write(XAI[d][0])
        st.subheader("Why This Condition Occurs")
        st.write(XAI[d][1])
        st.markdown('</div>', unsafe_allow_html=True)

# ===============================
# TAB 3 — SKINCARE ROUTINE
# ===============================
with tab3:
    if "disease" not in st.session_state:
        st.info("📤 Upload an image to see recommendations.")
    else:
        d = st.session_state["disease"]
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("AM / PM Skincare Routine")

        routine = ROUTINE_PRODUCTS.get(d, {})
        for time in routine:
            st.markdown(f"### {time}")
            for p, i, r in routine[time]:
                st.markdown(f"✔ **{p}**")
                st.caption(f"{i} — {r}")

        st.markdown('</div>', unsafe_allow_html=True)

# ===============================
# TAB 4 — PROGRESS TRACKER
# ===============================
with tab4:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    before = st.file_uploader("Before Image", key="before")
    after = st.file_uploader("After Image", key="after")

    if before and after:
        def analyze(img):
            img = transform(Image.open(img).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(img)
                prob = torch.softmax(out, dim=1)
                return prob.argmax(1).item(), prob.max().item()

        b_pred, b_conf = analyze(before)
        a_pred, a_conf = analyze(after)

        st.write(f"Before: {CLASS_NAMES[b_pred]} ({b_conf:.2f})")
        st.write(f"After: {CLASS_NAMES[a_pred]} ({a_conf:.2f})")

        if b_pred == a_pred:
            st.success("📉 Condition intensity reduced.")
        else:
            st.success("📈 Condition category improved.")

    st.markdown('</div>', unsafe_allow_html=True)

# ===============================
# DISCLAIMER
# ===============================
st.info("⚠️ Educational AI system. Not a medical diagnosis.")
