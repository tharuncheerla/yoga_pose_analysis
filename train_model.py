import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

CSV_FILE = "yoga_pose_landmarks.csv"
MODEL_FILENAME = "yoga_pose_classifier.pkl" # Must match the name in your app

print(f"Loading dataset from '{CSV_FILE}'...")
df = pd.read_csv(CSV_FILE)

print("Preparing data for training...")
X = df.drop('pose_name', axis=1) 
y = df['pose_name']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Data split into {len(X_train)} training samples and {len(X_test)} testing samples.")

print("Training the RandomForestClassifier model...")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print("✅ Model training complete!")

print("\n--- Model Evaluation ---")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"🎯 Accuracy on test data: {accuracy * 100:.2f}%")
print("\n📋 Detailed Classification Report:")
print(classification_report(y_test, y_pred))

print(f"\n💾 Saving the trained model to '{MODEL_FILENAME}'...")
joblib.dump(model, MODEL_FILENAME)
print(f"✅ Model saved successfully! You can now use this file in your Yoga Coach app.")