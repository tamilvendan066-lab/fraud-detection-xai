"""
MODEL 1: Fraud Detection WITHOUT Explanation (Black Box)
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load data
print("Loading data...")
df = pd.read_csv("C:\\Users\\tamil\\Downloads\\credit_card_fraud_dataset.csv")

# Prepare features
print("Preparing features...")
data = df.copy()

# Convert Location to numbers
locations = data['Location'].unique()
location_dict = {loc: i for i, loc in enumerate(locations)}
data['Location_Code'] = data['Location'].map(location_dict)

# Convert TransactionType to numbers
data['Type_Code'] = (data['TransactionType'] == 'purchase').astype(int)

# Features and target
X = data[['Amount', 'Location_Code', 'Type_Code']].values
y = data['IsFraud'].values

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
print("Training Model 1...")
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

# Test model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n Model 1 Accuracy: {accuracy:.2%}")

# Make a prediction
test_example = X_test[0]
prediction = model.predict([test_example])[0]

print(f"\nExample Transaction:")
print(f"  Amount: ${test_example[0]:.2f}")
print(f"  Location Code: {int(test_example[1])}")
print(f"  Type Code: {int(test_example[2])}")
print(f"  Prediction: {'FRAUD' if prediction == 1 else 'LEGITIMATE'}")

print(f"\n PROBLEM: We don't know WHY it made this prediction!")
print(f"   This is a BLACK BOX - just gives yes/no answer, no explanation")
