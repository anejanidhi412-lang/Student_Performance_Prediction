import pandas as pd
import numpy as np
from datetime import datetime

# Set random seed for reproducibility
np.random.seed(42)

# Number of students
n_students = 500

# Generate student data with more realistic distribution
data = {
    'student_id': [f'STU{str(i).zfill(3)}' for i in range(1, n_students + 1)],
    'attendance': np.random.randint(40, 100, n_students),  # Attendance percentage
    'study_hours': np.random.uniform(1, 15, n_students),  # Study hours per week
    'previous_score': np.random.randint(30, 95, n_students),  # Previous exam score
    'sleep_hours': np.random.uniform(4, 10, n_students),  # Sleep hours per day
    'extracurricular': np.random.choice([0, 1], n_students, p=[0.5, 0.5]),  # 0=No, 1=Yes
    'family_support': np.random.choice([0, 1, 2], n_students, p=[0.3, 0.4, 0.3]),  # 0=Low, 1=Medium, 2=High
    'internet_access': np.random.choice([0, 1], n_students, p=[0.2, 0.8])  # 0=No, 1=Yes
}

df = pd.DataFrame(data)

# Calculate final score based on features with more realistic weights
df['final_score'] = (
    df['attendance'] * 0.25 +
    df['study_hours'] * 1.5 +
    df['previous_score'] * 0.35 +
    df['sleep_hours'] * 1.0 +
    df['extracurricular'] * 3 +
    df['family_support'] * 2.5 +
    df['internet_access'] * 3 +
    np.random.normal(0, 8, n_students)  # More random noise for realistic variation
)

# Ensure scores are between 0 and 100
df['final_score'] = df['final_score'].clip(0, 100)

# Create pass/fail label (1 = Pass, 0 = Fail)
# Pass threshold is 50%
df['pass_status'] = (df['final_score'] >= 50).astype(int)

# Create risk category
df['risk_category'] = df['final_score'].apply(lambda x: 
    'High Risk' if x < 40 else 
    'Medium Risk' if x < 60 else 
    'Low Risk'
)

# Round numeric columns to 2 decimal places
df['study_hours'] = df['study_hours'].round(2)
df['sleep_hours'] = df['sleep_hours'].round(2)
df['final_score'] = df['final_score'].round(2)

# Save to CSV
df.to_csv('student_data.csv', index=False)
print("="*50)
print("DATA GENERATION COMPLETED")
print("="*50)
print(f"Total students: {len(df)}")
print(f"Passing students: {df['pass_status'].sum()}")
print(f"Failing students: {len(df) - df['pass_status'].sum()}")
print(f"Pass Rate: {(df['pass_status'].sum()/len(df))*100:.2f}%")
print("\nFirst 5 rows of data:")
print(df.head())
print("\nData statistics:")
print(df[['attendance', 'study_hours', 'previous_score', 'final_score']].describe())
print("\nClass Distribution:")
print(df['pass_status'].value_counts())