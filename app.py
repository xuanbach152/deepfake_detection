import streamlit as st
import os

st.set_page_config(page_title="Deepfake Detector", layout="centered")

css_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Hero ──
st.markdown("""
<div style="text-align:center; padding:40px 0 36px;">
    <div style="font-size:3rem; font-weight:800; color:#111827;
                letter-spacing:-1.5px; line-height:1.1; margin-bottom:16px;">
        Deepfake Detector
    </div>
    <div style="font-size:1.05rem; color:#4b5563; max-width:480px;
                margin:0 auto; line-height:1.75;">
        Hệ thống phát hiện khuôn mặt giả mạo bằng Deep Learning,
        ứng dụng trong quy trình xác minh danh tính eKYC.
    </div>
</div>
""", unsafe_allow_html=True)

# ── Cards ──
col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("""
    <div style="background:#fff; border:1px solid #e5e7eb; border-top:4px solid #16a34a;
                border-radius:14px; padding:32px 28px 28px;
                box-shadow:0 2px 8px rgba(0,0,0,0.06);">
        <div style="font-size:1.3rem;font-weight:800;color:#111827;margin-bottom:14px;">
            Phát hiện ảnh
        </div>
        <div style="font-size:0.97rem;color:#4b5563;line-height:1.75;">
            Upload ảnh — hệ thống phát hiện khuôn mặt, cắt và phân loại bằng EfficientNet-B4.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    if st.button("Phát hiện ảnh", key="btn_img", use_container_width=True):
        st.switch_page("pages/image_detection.py")

with col2:
    st.markdown("""
    <div style="background:#fff; border:1px solid #e5e7eb; border-top:4px solid #16a34a;
                border-radius:14px; padding:32px 28px 28px;
                box-shadow:0 2px 8px rgba(0,0,0,0.06);">
        <div style="font-size:1.3rem;font-weight:800;color:#111827;margin-bottom:14px;">
            Phát hiện video
        </div>
        <div style="font-size:0.97rem;color:#4b5563;line-height:1.75;">
            Upload video — trích 20 frame, phát hiện khuôn mặt từng frame và tổng hợp theo đa số.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    if st.button("Phát hiện video", key="btn_vid", use_container_width=True):
        st.switch_page("pages/video_detection.py")

# ── Pipeline ──
st.write("")
st.markdown("""
<div style="background:#fff; border:1px solid #e5e7eb; border-radius:14px;
            overflow:hidden; box-shadow:0 2px 8px rgba(0,0,0,0.06);">
    <div style="background:#f9fafb; border-bottom:1px solid #e5e7eb;
                padding:12px 24px; font-size:0.7rem; font-weight:700;
                color:#6b7280; text-transform:uppercase; letter-spacing:1.4px;">
        Pipeline xử lý
    </div>
    <div style="display:flex; align-items:stretch;">
        <div style="flex:1; padding:24px 20px; border-right:1px solid #f3f4f6;">
            <div style="font-size:0.75rem;font-weight:700;color:#16a34a;letter-spacing:1px;margin-bottom:8px;">01</div>
            <div style="font-size:1rem;font-weight:700;color:#111827;margin-bottom:6px;">Upload</div>
            <div style="font-size:0.85rem;color:#6b7280;line-height:1.55;">Tải ảnh hoặc video lên hệ thống</div>
        </div>
        <div style="flex:1; padding:24px 20px; border-right:1px solid #f3f4f6;">
            <div style="font-size:0.75rem;font-weight:700;color:#16a34a;letter-spacing:1px;margin-bottom:8px;">02</div>
            <div style="font-size:1rem;font-weight:700;color:#111827;margin-bottom:6px;">Phát hiện mặt</div>
            <div style="font-size:0.85rem;color:#6b7280;line-height:1.55;">OpenCV DNN ResNet SSD</div>
        </div>
        <div style="flex:1; padding:24px 20px; border-right:1px solid #f3f4f6;">
            <div style="font-size:0.75rem;font-weight:700;color:#16a34a;letter-spacing:1px;margin-bottom:8px;">03</div>
            <div style="font-size:1rem;font-weight:700;color:#111827;margin-bottom:6px;">Crop & Resize</div>
            <div style="font-size:0.85rem;color:#6b7280;line-height:1.55;">224×224, normalize ImageNet</div>
        </div>
        <div style="flex:1; padding:24px 20px;">
            <div style="font-size:0.75rem;font-weight:700;color:#16a34a;letter-spacing:1px;margin-bottom:8px;">04</div>
            <div style="font-size:1rem;font-weight:700;color:#111827;margin-bottom:6px;">Phân loại</div>
            <div style="font-size:0.85rem;color:#6b7280;line-height:1.55;">Real / Fake + xác suất</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)
