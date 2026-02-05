import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.preprocess import preprocess_data

# Load & preprocess data
X_train, X_test, y_train, y_test, scaler = preprocess_data(
    "dataset/student_data.csv"
)

# Train models
lr = LogisticRegression()
rf = RandomForestClassifier(n_estimators=100, random_state=42)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

# Evaluate
lr_acc = accuracy_score(y_test, lr.predict(X_test))
rf_acc = accuracy_score(y_test, rf.predict(X_test))

print("Logistic Regression Accuracy:", lr_acc)
print("Random Forest Accuracy:", rf_acc)

# Save best model
best_model = rf if rf_acc > lr_acc else lr

joblib.dump(best_model, "model/student_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("Model saved successfully!")
