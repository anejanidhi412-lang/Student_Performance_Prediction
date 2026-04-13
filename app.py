import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="📚",
    layout="wide"
)

# Load models and scaler
@st.cache_resource
def load_models():
    try:
        logreg_model = joblib.load('logreg_model.pkl')
        knn_model = joblib.load('knn_model.pkl')
        scaler = joblib.load('scaler.pkl')
        feature_names = joblib.load('feature_names.pkl')
        return logreg_model, knn_model, scaler, feature_names, True
    except Exception as e:
        return None, None, None, None, False

logreg_model, knn_model, scaler, feature_names, models_loaded = load_models()

if not models_loaded:
    st.error("⚠️ Models not found! Please run 'python model_train.py' first to train the models.")
    st.stop()

# Title and description
st.title("📚 Student Performance Prediction & Risk Analysis System")
st.markdown("""
This system predicts student performance and analyzes academic risk using Machine Learning.
Enter student information below to get predictions and personalized recommendations.
""")

# Sidebar for input
st.sidebar.header("📝 Student Information")

# Input fields
attendance = st.sidebar.slider(
    "Attendance Percentage (%)",
    min_value=0, max_value=100, value=75, step=5
)

study_hours = st.sidebar.slider(
    "Study Hours per Week",
    min_value=0.0, max_value=20.0, value=8.0, step=0.5
)

previous_score = st.sidebar.slider(
    "Previous Exam Score (%)",
    min_value=0, max_value=100, value=65, step=5
)

sleep_hours = st.sidebar.slider(
    "Sleep Hours per Day",
    min_value=0.0, max_value=12.0, value=7.0, step=0.5
)

extracurricular = st.sidebar.selectbox(
    "Extracurricular Activities",
    options=["Yes", "No"]
)

family_support = st.sidebar.selectbox(
    "Family Support Level",
    options=["High", "Medium", "Low"]
)

internet_access = st.sidebar.selectbox(
    "Internet Access at Home",
    options=["Yes", "No"]
)

# Convert categorical to numeric
extracurricular_num = 1 if extracurricular == "Yes" else 0
family_support_num = {"High": 2, "Medium": 1, "Low": 0}[family_support]
internet_access_num = 1 if internet_access == "Yes" else 0

# Create feature array
student_data = np.array([[
    attendance, study_hours, previous_score, sleep_hours,
    extracurricular_num, family_support_num, internet_access_num
]])

# Main content area
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Student Profile")
    profile_data = {
        "Feature": ["Attendance", "Study Hours", "Previous Score", "Sleep Hours", 
                    "Extracurricular", "Family Support", "Internet Access"],
        "Value": [f"{attendance}%", f"{study_hours} hrs/week", f"{previous_score}%", 
                  f"{sleep_hours} hrs/day", extracurricular, family_support, internet_access]
    }
    profile_df = pd.DataFrame(profile_data)
    st.table(profile_df)

with col2:
    st.subheader("📈 Performance Metrics")
    
    # Create gauge charts for key metrics
    fig_attendance = go.Figure(go.Indicator(
        mode="gauge+number",
        value=attendance,
        title={'text': "Attendance"},
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={'axis': {'range': [None, 100]},
               'bar': {'color': "darkblue"},
               'steps': [
                   {'range': [0, 60], 'color': "red"},
                   {'range': [60, 75], 'color': "yellow"},
                   {'range': [75, 100], 'color': "green"}]}
    ))
    st.plotly_chart(fig_attendance, use_container_width=True)

# Make predictions
# Scale the data
student_scaled = scaler.transform(student_data)

# Get predictions
logreg_pred = logreg_model.predict(student_scaled)[0]
knn_pred = knn_model.predict(student_scaled)[0]

# Get probabilities
logreg_proba = logreg_model.predict_proba(student_scaled)[0]
knn_proba = knn_model.predict_proba(student_scaled)[0]

# Display predictions
st.subheader("🎯 Prediction Results")

col3, col4, col5 = st.columns(3)

with col3:
    st.metric(
        label="Logistic Regression Prediction",
        value="PASS" if logreg_pred == 1 else "FAIL",
        delta=f"Confidence: {logreg_proba[1]*100:.1f}%" if logreg_pred == 1 else f"Confidence: {logreg_proba[0]*100:.1f}%"
    )

with col4:
    st.metric(
        label="KNN Prediction",
        value="PASS" if knn_pred == 1 else "FAIL",
        delta=f"Confidence: {knn_proba[1]*100:.1f}%" if knn_pred == 1 else f"Confidence: {knn_proba[0]*100:.1f}%"
    )

# Risk Analysis
st.subheader("⚠️ Risk Analysis")

# Calculate risk score (average of both models' pass probability)
risk_score = (logreg_proba[1] + knn_proba[1]) / 2

if risk_score >= 0.7:
    risk_level = "Low Risk"
    risk_color = "green"
    risk_icon = "🟢"
    recommendation = "Student is on track! Continue good study habits."
elif risk_score >= 0.4:
    risk_level = "Medium Risk"
    risk_color = "orange"
    risk_icon = "🟡"
    recommendation = "Needs improvement in some areas. See suggestions below."
else:
    risk_level = "High Risk"
    risk_color = "red"
    risk_icon = "🔴"
    recommendation = "Critical intervention needed. Follow recommendations immediately."

col6, col7 = st.columns(2)

with col6:
    st.markdown(f"""
    <div style='padding: 20px; border-radius: 10px; background-color: {risk_color}20;'>
        <h3 style='color: {risk_color};'>{risk_icon} Risk Level: {risk_level}</h3>
        <p><strong>Pass Probability:</strong> {risk_score*100:.1f}%</p>
        <p><strong>Fail Probability:</strong> {(1-risk_score)*100:.1f}%</p>
    </div>
    """, unsafe_allow_html=True)

with col7:
    # Create a progress bar for pass probability
    fig_progress = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_score * 100,
        title={'text': "Success Probability"},
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={'axis': {'range': [None, 100]},
               'bar': {'color': risk_color},
               'steps': [
                   {'range': [0, 40], 'color': "red"},
                   {'range': [40, 70], 'color': "yellow"},
                   {'range': [70, 100], 'color': "green"}]}
    ))
    st.plotly_chart(fig_progress, use_container_width=True)

# Recommendations
st.subheader("💡 Personalized Recommendations")

recommendations = []

if attendance < 75:
    recommendations.append(f"📌 Increase attendance to 75% or higher (Current: {attendance}%)")
if study_hours < 10:
    recommendations.append(f"📌 Increase study hours (Current: {study_hours} hrs/week, Target: 10+ hrs)")
if previous_score < 60:
    recommendations.append(f"📌 Focus on improving fundamental concepts (Current score: {previous_score}%)")
if sleep_hours < 7:
    recommendations.append(f"📌 Get more sleep for better concentration (Current: {sleep_hours} hrs, Target: 7-8 hrs)")
if extracurricular_num == 0:
    recommendations.append("📌 Consider joining extracurricular activities for holistic development")
if family_support_num == 0:
    recommendations.append("📌 Seek additional academic support from school counselors")
if internet_access_num == 0:
    recommendations.append("📌 Utilize school computer labs for online learning resources")

if recommendations:
    for rec in recommendations:
        st.write(rec)
else:
    st.success("🎉 Excellent! Student is meeting all recommended criteria. Keep up the good work!")

# Feature importance analysis
st.subheader("🔍 Key Factors Affecting Performance")

# Display feature impact based on current values
impact_data = []

# Attendance impact
if attendance < 75:
    impact_data.append({"Factor": "Attendance", "Impact": "High", "Current": f"{attendance}%", "Recommendation": "Increase to 75%+"})
else:
    impact_data.append({"Factor": "Attendance", "Impact": "Good", "Current": f"{attendance}%", "Recommendation": "Maintain"})

# Study hours impact
if study_hours < 8:
    impact_data.append({"Factor": "Study Hours", "Impact": "Critical", "Current": f"{study_hours} hrs", "Recommendation": "Increase to 10+ hrs"})
elif study_hours < 12:
    impact_data.append({"Factor": "Study Hours", "Impact": "Moderate", "Current": f"{study_hours} hrs", "Recommendation": "Consider increasing"})
else:
    impact_data.append({"Factor": "Study Hours", "Impact": "Optimal", "Current": f"{study_hours} hrs", "Recommendation": "Excellent"})

# Previous score impact
if previous_score < 50:
    impact_data.append({"Factor": "Previous Score", "Impact": "High Concern", "Current": f"{previous_score}%", "Recommendation": "Needs foundation review"})
elif previous_score < 70:
    impact_data.append({"Factor": "Previous Score", "Impact": "Moderate", "Current": f"{previous_score}%", "Recommendation": "Focus on weak areas"})
else:
    impact_data.append({"Factor": "Previous Score", "Impact": "Strong", "Current": f"{previous_score}%", "Recommendation": "Build on strengths"})

impact_df = pd.DataFrame(impact_data)
st.table(impact_df)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>Student Performance Prediction System | Powered by Machine Learning</p>
    <p>Models used: Logistic Regression & K-Nearest Neighbors (KNN)</p>
</div>
""", unsafe_allow_html=True)