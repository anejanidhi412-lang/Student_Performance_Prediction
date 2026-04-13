import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load the data
print("="*50)
print("LOADING STUDENT DATA")
print("="*50)
df = pd.read_csv('student_data.csv')

# Prepare features and target
feature_columns = ['attendance', 'study_hours', 'previous_score', 'sleep_hours', 
                   'extracurricular', 'family_support', 'internet_access']
X = df[feature_columns]
y = df['pass_status']

print(f"Dataset shape: {df.shape}")
print(f"Features: {feature_columns}")
print(f"Target distribution:\n{y.value_counts()}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Logistic Regression Model
print("\n" + "="*50)
print("TRAINING LOGISTIC REGRESSION MODEL")
print("="*50)
logreg_model = LogisticRegression(random_state=42, max_iter=1000)
logreg_model.fit(X_train_scaled, y_train)

# Make predictions
y_pred_logreg = logreg_model.predict(X_test_scaled)

# Calculate accuracy
logreg_accuracy = accuracy_score(y_test, y_pred_logreg)
print(f"Logistic Regression Accuracy: {logreg_accuracy:.4f}")
print("\nLogistic Regression Classification Report:")
print(classification_report(y_test, y_pred_logreg, target_names=['Fail', 'Pass']))
print("Logistic Regression Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_logreg))

# Train KNN Model
print("\n" + "="*50)
print("TRAINING KNN MODEL")
print("="*50)
# Find best k value
best_k = 5
best_accuracy = 0
for k in range(3, 16, 2):
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train_scaled, y_train)
    y_pred_temp = knn_temp.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred_temp)
    print(f"K={k}, Accuracy: {acc:.4f}")
    if acc > best_accuracy:
        best_accuracy = acc
        best_k = k

print(f"\nBest K value: {best_k} with accuracy: {best_accuracy:.4f}")

knn_model = KNeighborsClassifier(n_neighbors=best_k)
knn_model.fit(X_train_scaled, y_train)

# Make predictions
y_pred_knn = knn_model.predict(X_test_scaled)

# Calculate accuracy
knn_accuracy = accuracy_score(y_test, y_pred_knn)
print(f"\nKNN Accuracy: {knn_accuracy:.4f}")
print("\nKNN Classification Report:")
print(classification_report(y_test, y_pred_knn, target_names=['Fail', 'Pass']))
print("KNN Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_knn))

# Save the models and scaler
print("\n" + "="*50)
print("SAVING MODELS")
joblib.dump(logreg_model, 'logreg_model.pkl')
joblib.dump(knn_model, 'knn_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(feature_columns, 'feature_names.pkl')
print("Models and scaler saved successfully!")

# Compare models
print("\n" + "="*50)
print("MODEL COMPARISON")
print("="*50)
print(f"Logistic Regression: {logreg_accuracy:.4f}")
print(f"KNN: {knn_accuracy:.4f}")

if logreg_accuracy > knn_accuracy:
    print("✓ Logistic Regression performs better on test data")
    best_model = 'logreg_model.pkl'
else:
    print("✓ KNN performs better on test data")
    best_model = 'knn_model.pkl'

print(f"\nBest model: {best_model}")
print("\nTRAINING COMPLETED SUCCESSFULLY!")