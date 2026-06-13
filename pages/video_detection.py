import streamlit as st
import os
import sys
import tempfile

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.video_model import predict_video

st.set_page_config(page_title="Phát hiện video", layout="centered")

css_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Header ──
st.markdown("""
<div style="padding:8px 0 20px;">
    <div style="font-size:2.2rem;font-weight:800;color:#111827;letter-spacing:-0.5px;margin-bottom:10px;">
        Phát hiện video
    </div>
    <div style="font-size:1rem;color:#6b7280;line-height:1.7;">
        Upload video — hệ thống trích 20 frame, định vị khuôn mặt và phân tích từng frame bằng EfficientNet-B4.
    </div>
</div>
""", unsafe_allow_html=True)
st.divider()

# ── Upload ──
uploaded = st.file_uploader("Chọn video (MP4, AVI, MOV)", type=["mp4", "avi", "mov"])

if uploaded is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    st.divider()

    col_vid, col_result = st.columns([3, 2], gap="large")

    with col_vid:
        st.markdown('<p style="font-size:0.9rem;font-weight:700;color:#374151;margin-bottom:10px;">Video gốc</p>', unsafe_allow_html=True)
        st.video(uploaded)

    with col_result:
        st.markdown('<p style="font-size:0.9rem;font-weight:700;color:#374151;margin-bottom:10px;">Kết quả phân tích</p>', unsafe_allow_html=True)

        with st.spinner("Đang phân tích..."):
            result = predict_video(None, tmp_path)
        os.unlink(tmp_path)

        if result["verdict"] == "UNKNOWN":
            st.warning("Không tìm thấy khuôn mặt trong video.")
        else:
            label    = result["verdict"]
            conf     = result["confidence"] * 100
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

        if result["total"] > 0:
            total  = result["total"]
            rcount = result["real_count"]
            fcount = result["fake_count"]

            st.markdown(f"""
            <div style="background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:18px 22px;margin-bottom:4px;">
                <div style="font-size:0.8rem;font-weight:600;color:#9ca3af;text-transform:uppercase;letter-spacing:0.8px;margin-bottom:10px;">
                    Thống kê ({total} frame)
                </div>
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span style="font-size:0.97rem;font-weight:600;color:#374151;">Real</span>
                    <span style="font-size:0.97rem;font-weight:700;color:#1d4ed8;">{rcount} / {total}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.progress(rcount / total)

            st.write("")
            st.markdown(f"""
            <div style="background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:18px 22px;margin-bottom:4px;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span style="font-size:0.97rem;font-weight:600;color:#374151;">Fake</span>
                    <span style="font-size:0.97rem;font-weight:700;color:#dc2626;">{fcount} / {total}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.progress(fcount / total)

    # ── Frame preview ──
    if result.get("images"):
        st.divider()
        images = result["images"]
        frames = result["frames"]
        count  = len(images)
        st.markdown(
            f'<p style="font-size:0.9rem;font-weight:700;color:#374151;margin-bottom:12px;">'
            f'Khuôn mặt trích xuất ({count} frame)</p>',
            unsafe_allow_html=True
        )
        COLS = 5
        for row_start in range(0, count, COLS):
            row_imgs   = images[row_start : row_start + COLS]
            row_frames = frames[row_start : row_start + COLS]
            cols = st.columns(COLS, gap="small")
            for col_idx, (img, frm) in enumerate(zip(row_imgs, row_frames)):
                with cols[col_idx]:
                    color = "#1d4ed8" if frm["label"] == "REAL" else "#dc2626"
                    st.image(img, use_container_width=True)
                    st.markdown(
                        f"<p style='text-align:center;font-size:0.78rem;color:{color};"
                        f"font-weight:700;margin-top:4px;'>t={frm['time']}s · {frm['label']}</p>",
                        unsafe_allow_html=True
                    )
