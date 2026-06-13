import streamlit as st
from PIL import Image
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.image_model import load_image_model, predict_image

st.set_page_config(page_title="Phát hiện ảnh", layout="centered")

css_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "effnet_b4_v2.pth"
)

@st.cache_resource
def get_model():
    return load_image_model(MODEL_PATH)

model = get_model()

# ── Header ──
st.markdown("""
<div style="padding:8px 0 20px;">
    <div style="font-size:2.2rem;font-weight:800;color:#111827;letter-spacing:-0.5px;margin-bottom:10px;">
        Phát hiện ảnh
    </div>
    <div style="font-size:1rem;color:#6b7280;line-height:1.7;">
        Upload ảnh — hệ thống tự động định vị khuôn mặt, cắt và phân tích bằng EfficientNet-B4.
    </div>
</div>
""", unsafe_allow_html=True)
st.divider()

# ── Upload ──
uploaded_file = st.file_uploader("Chọn ảnh (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Đang phân tích..."):
        result = predict_image(model, image)

    st.divider()

    col_img, col_result = st.columns([1, 1], gap="large")

    # ── Ảnh ──
    with col_img:
        st.markdown('<p style="font-size:0.9rem;font-weight:700;color:#374151;margin-bottom:10px;">Ảnh đầu vào</p>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)

        if result["face_found"]:
            st.write("")
            st.markdown('<p style="font-size:0.9rem;font-weight:700;color:#374151;margin-bottom:10px;">Khuôn mặt phát hiện</p>', unsafe_allow_html=True)
            st.image(result["face_image"], use_container_width=True)
        else:
            st.warning("Không tìm thấy khuôn mặt — dùng ảnh gốc.")

    # ── Kết quả ──
    with col_result:
        st.markdown('<p style="font-size:0.9rem;font-weight:700;color:#374151;margin-bottom:10px;">Kết quả phân tích</p>', unsafe_allow_html=True)

        label = result["label"]
        conf  = result["confidence"] * 100
        rp    = result["real_prob"] * 100
        fp    = result["fake_prob"] * 100

        v_color  = "#1d4ed8" if label == "REAL" else "#dc2626"
        v_bg     = "#eff6ff" if label == "REAL" else "#fef2f2"
        v_border = "#bfdbfe" if label == "REAL" else "#fecaca"
        st.markdown(f"""
        <div style="background:{v_bg};border:1.5px solid {v_border};border-radius:14px;padding:24px 26px;margin-bottom:20px;">
            <div style="font-size:2.4rem;font-weight:800;color:{v_color};line-height:1.1;margin-bottom:8px;">
                {label}
            </div>
            <div style="font-size:1rem;color:#374151;">
                Độ tin cậy: <strong style="color:{v_color};">{conf:.1f}%</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style="background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:18px 22px;margin-bottom:4px;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-size:0.97rem;font-weight:600;color:#374151;">Real</span>
                <span style="font-size:0.97rem;font-weight:700;color:#1d4ed8;">{rp:.1f}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.progress(result["real_prob"])

        st.write("")
        st.markdown(f"""
        <div style="background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:18px 22px;margin-bottom:4px;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-size:0.97rem;font-weight:600;color:#374151;">Fake</span>
                <span style="font-size:0.97rem;font-weight:700;color:#dc2626;">{fp:.1f}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.progress(result["fake_prob"])
