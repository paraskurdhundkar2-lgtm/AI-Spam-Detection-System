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
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "role" not in st.session_state:
    st.session_state.role = ""

if "admin_history" not in st.session_state:
    st.session_state.admin_history = []

if "student_history" not in st.session_state:
    st.session_state.student_history = []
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

# ---------------- LOGIN PAGE ----------------
if not st.session_state.logged_in:

    st.title("📩 AI Spam Detection System")
    st.subheader("Machine Learning Based Message Classification")

    st.markdown("---")
    st.header("🔐 Login")

    username = st.text_input("Enter Username")
    password = st.text_input("Enter Password", type="password")

    if st.button("Login"):

        if username == "admin" and password == "admin123":
            st.session_state.logged_in = True
            st.session_state.role = "Admin"
            st.rerun()

        elif username == "student" and password == "student123":
            st.session_state.logged_in = True
            st.session_state.role = "Student"
            st.rerun()

        else:
            st.error("Invalid Username or Password!")

    st.info("Admin and Student demo login available.")
    st.stop()

# ---------------- SIDEBAR ----------------
st.sidebar.title("📩 AI Spam Detector")
st.sidebar.success(f"Logged in as: {st.session_state.role}")

if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.session_state.role = ""
    st.rerun()

# ---------------- MAIN TITLE ----------------
st.title("📩 AI Spam Detection System")
st.write("Machine Learning Based Message Classification")
st.markdown("---")

# ==================================================
# STUDENT DASHBOARD
# ==================================================
if st.session_state.role == "Student":

    st.header("🎓 Student Dashboard")
    st.write("Enter your SMS message below to check whether it is Spam or Normal.")

    message = st.text_area("Enter Your Message")

    if st.button("🔍 Detect Message"):

        if message.strip():

            prediction = model.predict([message])[0]

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([message])[0]
                confidence = max(probabilities) * 100
            else:
                confidence = None

            result = "Spam" if prediction == "spam" else "Normal"

            st.session_state.student_history.append({
    "Message": message,
    "Result": result
})

            if result == "Spam":
                st.error("🚨 This Message is SPAM!")
            else:
                st.success("✅ This Message is NORMAL!")

            if confidence is not None:
                st.metric("Confidence", f"{confidence:.2f}%")

        else:
            st.warning("Please enter a message.")

# ==================================================
# ADMIN DASHBOARD
# ==================================================
elif st.session_state.role == "Admin":

    st.header("👨‍💻 Admin Dashboard")

    tab1, tab2, tab3 = st.tabs([
        "📩 Single Detection",
        "📂 Bulk Detection",
        "📊 Analytics & History"
    ])

    # ---------------- SINGLE DETECTION ----------------
    with tab1:

        st.subheader("Single SMS Detection")

        message = st.text_area("Enter SMS Message", key="admin_message")

        if st.button("🔍 Detect SMS", key="admin_detect"):

            if message.strip():

                prediction = model.predict([message])[0]

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba([message])[0]
                    confidence = max(probabilities) * 100
                else:
                    confidence = None

                result = "Spam" if prediction == "spam" else "Normal"

                st.session_state.admin_history.append({
    "Message": message,
    "Result": result
})
                if result == "Spam":
                    st.error("🚨 Spam Message Detected!")
                else:
                    st.success("✅ Normal Message")

                if confidence is not None:
                    st.metric("Confidence", f"{confidence:.2f}%")

            else:
                st.warning("Please enter a message.")

    # ---------------- BULK DETECTION ----------------
    with tab2:

        st.subheader("Bulk SMS Detection")

        uploaded_file = st.file_uploader(
            "Upload CSV File",
            type=["csv"]
        )

        if uploaded_file is not None:

            df = pd.read_csv(uploaded_file)

            if "message" in df.columns:

                if st.button("Detect All Messages"):

                    df["Result"] = model.predict(
                        df["message"].fillna("").astype(str)
                    )

                    df["Result"] = df["Result"].apply(
                        lambda x: "Spam" if x == "spam" else "Normal"
                    )

                    st.dataframe(df, use_container_width=True)

                    for _, row in df.iterrows():
                        st.session_state.admin_history.append({
    "Message": row["message"],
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

    # ---------------- ANALYTICS ----------------
    with tab3:

        st.subheader("📊 System Analytics")

        history = st.session_state.admin_history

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

            csv_history = history_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "⬇️ Download History",
                data=csv_history,
                file_name="detection_history.csv",
                mime="text/csv"
            )

            if st.button("🗑️ Clear History"):
                st.session_state.admin_history = []
                st.rerun()

        else:
            st.info("No detection history available yet.")

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("AI Spam Detection System | FY B.Sc. AIML Project")