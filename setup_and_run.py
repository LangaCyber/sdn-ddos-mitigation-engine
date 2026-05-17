import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import sys

# Force output to flush immediately
sys.stdout.reconfigure(line_buffering=True)

print("\n=========================================")
print("   RUNNING OFFLINE SECURITY ML PIPELINE   ")
print("=========================================\n")

base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_dir, "data", "raw", "network_traffic.csv")

if not os.path.exists(data_path):
    data_path = os.path.join(base_dir, "network_traffic.csv")

if not os.path.exists(data_path):
    print(f"❌ ERROR: Could not find data file at {data_path}")
    sys.exit(1)

print("[1/4] Loading and cleaning dataset...")
df = pd.read_csv(data_path)

if 'id' in df.columns:
    df = df.drop(columns=['id'])
df = df.dropna()

print("[2/4] Encoding categorical protocols and scaling features...")
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col].astype(str))

X = df.drop(columns=['label'])
y = df['label']

# Split data (using a smaller test size since our dummy dataset is small)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- NEW: STEP 3: TRAIN THE AI MODEL ---
print("[3/4] Training Random Forest Threat Detection Model...")
# n_estimators is the number of decision trees in the forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)
print("--> Model training complete.")

# --- NEW: STEP 4: EVALUATE PERFORMANCE ---
print("[4/4] Evaluating model on unseen test traffic...")
predictions = model.predict(X_test_scaled)

print("\n=========================================")
print("📊       MODEL PERFORMANCE METRICS       ")
print("=========================================")
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))
print("=========================================")
print("🎉 SUCCESS! Threat Detection Engine is fully functional!")