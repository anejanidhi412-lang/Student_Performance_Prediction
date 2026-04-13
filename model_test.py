import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("="*50)
print("MODEL TESTING")
print("="*50)

# Load the saved models and scaler
print("\nLoading models and scaler...")
try:
    logreg_model = joblib.load('logreg_model.pkl')
    knn_model = joblib.load('knn_model.pkl')
    scaler = joblib.load('scaler.pkl')
    feature_names = joblib.load('feature_names.pkl')
    print("✓ Models loaded successfully")
except Exception as e:
    print(f"✗ Error loading models: {e}")
    exit()

# Load the data
df = pd.read_csv('student_data.csv')

# Prepare features and target
X = df[feature_names]
y = df['pass_status']

# Scale the features
X_scaled = scaler.transform(X)

# Test Logistic Regression
print("\n" + "="*50)
print("TESTING LOGISTIC REGRESSION MODEL")
print("="*50)
y_pred_logreg = logreg_model.predict(X_scaled)
logreg_accuracy = accuracy_score(y, y_pred_logreg)
print(f"Overall Accuracy: {logreg_accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y, y_pred_logreg, target_names=['Fail', 'Pass']))
print("\nConfusion Matrix:")
print(confusion_matrix(y, y_pred_logreg))

# Test KNN
print("\n" + "="*50)
print("TESTING KNN MODEL")
print("="*50)
y_pred_knn = knn_model.predict(X_scaled)
knn_accuracy = accuracy_score(y, y_pred_knn)
print(f"Overall Accuracy: {knn_accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y, y_pred_knn, target_names=['Fail', 'Pass']))
print("\nConfusion Matrix:")
print(confusion_matrix(y, y_pred_knn))

# Test with sample students
print("\n" + "="*50)
print("TESTING WITH SAMPLE STUDENTS")
print("="*50)

# Create 5 sample students with different profiles
sample_students = pd.DataFrame({
    'attendance': [95, 70, 45, 85, 60, 50, 80],
    'study_hours': [12, 5, 2, 10, 4, 3, 8],
    'previous_score': [90, 65, 35, 80, 55, 40, 70],
    'sleep_hours': [8, 6, 5, 7, 5.5, 4, 7.5],
    'extracurricular': [1, 1, 0, 1, 0, 0, 1],
    'family_support': [2, 1, 0, 2, 1, 0, 2],
    'internet_access': [1, 1, 0, 1, 1, 0, 1]
})

print("\nSample Student Profiles:")
for i in range(len(sample_students)):
    print(f"\n--- Student {i+1} ---")
    print(f"  Attendance: {sample_students.iloc[i]['attendance']}%")
    print(f"  Study Hours: {sample_students.iloc[i]['study_hours']} hrs/week")
    print(f"  Previous Score: {sample_students.iloc[i]['previous_score']}%")
    print(f"  Sleep Hours: {sample_students.iloc[i]['sleep_hours']} hrs/day")
    print(f"  Extracurricular: {'Yes' if sample_students.iloc[i]['extracurricular']==1 else 'No'}")
    print(f"  Family Support: {['Low', 'Medium', 'High'][int(sample_students.iloc[i]['family_support'])]}")
    print(f"  Internet Access: {'Yes' if sample_students.iloc[i]['internet_access']==1 else 'No'}")

# Scale sample data
sample_scaled = scaler.transform(sample_students)

# Make predictions with both models
logreg_predictions = logreg_model.predict(sample_scaled)
knn_predictions = knn_model.predict(sample_scaled)

# Get probabilities for risk analysis
logreg_proba = logreg_model.predict_proba(sample_scaled)
knn_proba = knn_model.predict_proba(sample_scaled)

print("\n" + "="*50)
print("PREDICTION RESULTS")
print("="*50)

results_data = []
for i in range(len(sample_students)):
    print(f"\n--- Student {i+1} Results ---")
    print(f"  Logistic Regression: {'✓ PASS' if logreg_predictions[i] == 1 else '✗ FAIL'}")
    print(f"  KNN: {'✓ PASS' if knn_predictions[i] == 1 else '✗ FAIL'}")
    print(f"  Pass Probability (LogReg): {logreg_proba[i][1]*100:.2f}%")
    print(f"  Pass Probability (KNN): {knn_proba[i][1]*100:.2f}%")
    
    # Average probability for risk assessment
    avg_prob = (logreg_proba[i][1] + knn_proba[i][1]) / 2
    
    # Risk assessment
    if avg_prob >= 0.7:
        risk = "🟢 LOW RISK"
        recommendation = "Student is on track"
    elif avg_prob >= 0.4:
        risk = "🟡 MEDIUM RISK"
        recommendation = "Needs improvement"
    else:
        risk = "🔴 HIGH RISK"
        recommendation = "Immediate intervention needed"
    
    print(f"  Risk Level: {risk}")
    print(f"  Recommendation: {recommendation}")
    
    results_data.append({
        'Student': i+1,
        'LogReg_Prediction': 'Pass' if logreg_predictions[i]==1 else 'Fail',
        'KNN_Prediction': 'Pass' if knn_predictions[i]==1 else 'Fail',
        'Pass_Probability': f"{avg_prob*100:.1f}%",
        'Risk_Level': risk
    })

# Display summary table
print("\n" + "="*50)
print("SUMMARY TABLE")
print("="*50)
results_df = pd.DataFrame(results_data)
print(results_df.to_string(index=False))

print("\n" + "="*50)
print("MODEL TESTING COMPLETED SUCCESSFULLY!")
print("="*50)