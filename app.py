import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="📩",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load("spam_model.pkl")

model = load_model()

# ---------------- SESSION STATE ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #172554);
    color: white;
}
h1, h2, h3 {
    color: #38BDF8 !important;
}
div.stButton > button {
    background-color: #0284C7;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MAIN TITLE ----------------
st.title("📩 AI Spam Detection System")
st.subheader("Machine Learning Based Message Classification")
st.markdown("---")

# ---------------- SIDEBAR ----------------
st.sidebar.title("📩 AI Spam Detector")
st.sidebar.info("Direct Access Dashboard")

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs([
    "📩 Single Detection",
    "📂 Bulk Detection",
    "📊 Analytics & History"
])

# ---------------- SINGLE DETECTION ----------------
with tab1:
    st.header("📩 Single SMS Detection")

    message = st.text_area(
        "Enter Your SMS Message",
        key="single_message"
    )

    if st.button("🔍 Detect Message"):
        if message.strip():
            prediction = str(model.predict([message])[0]).lower()

            if prediction == "spam":
                result = "Spam"
                st.error("🚨 This Message is SPAM!")
            else:
                result = "Normal"
                st.success("✅ This Message is NORMAL!")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([message])[0]
                confidence = max(probabilities) * 100
                st.metric("Confidence", f"{confidence:.2f}%")

            st.session_state.history.append({
                "Message": message,
                "Result": result
            })
        else:
            st.warning("Please enter a message.")

# ---------------- BULK DETECTION ----------------
with tab2:
    st.header("📂 Bulk SMS Detection")

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)

            if "message" in df.columns:
                st.write("Uploaded Messages:")
                st.dataframe(df, use_container_width=True)

                if st.button("🔍 Detect All Messages"):
                    df["Result"] = model.predict(
                        df["message"].fillna("").astype(str)
                    )

                    df["Result"] = df["Result"].apply(
                        lambda x: "Spam" if str(x).lower() == "spam" else "Normal"
                    )

                    st.success("Detection Completed!")
                    st.dataframe(df, use_container_width=True)

                    for _, row in df.iterrows():
                        st.session_state.history.append({
                            "Message": str(row["message"]),
                            "Result": row["Result"]
                        })

                    csv = df.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "⬇️ Download Results",
                        data=csv,
                        file_name="spam_detection_results.csv",
                        mime="text/csv"
                    )
            else:
                st.error("CSV file must contain a 'message' column.")

        except Exception as e:
            st.error(f"Unable to read CSV file: {e}")

# ---------------- ANALYTICS & HISTORY ----------------
with tab3:
    st.header("📊 System Analytics")

    history = st.session_state.history

    total = len(history)
    spam_count = sum(
        1 for item in history if item["Result"] == "Spam"
    )
    normal_count = total - spam_count

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Messages", total)
    col2.metric("Spam Messages", spam_count)
    col3.metric("Normal Messages", normal_count)

    st.markdown("---")

    if total > 0:
        history_df = pd.DataFrame(history)

        st.subheader("Detection History")
        st.dataframe(history_df, use_container_width=True)

        st.subheader("Spam vs Normal Messages")

        fig, ax = plt.subplots()

        ax.pie(
            [spam_count, normal_count],
            labels=["Spam", "Normal"],
            autopct="%1.1f%%",
            startangle=90
        )

        ax.axis("equal")
        st.pyplot(fig)
        plt.close(fig)

        csv_history = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download History",
            data=csv_history,
            file_name="detection_history.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("No detection history available yet.")

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("AI Spam Detection System | FY B.Sc. AIML Project")