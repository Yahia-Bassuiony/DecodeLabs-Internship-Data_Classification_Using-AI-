import pandas as pd
import numpy as np
from sklearn.datasets import load_iris

#-----------------------------------------------------------
# Load Dataset

iris = load_iris()

df = pd.DataFrame(
    data=iris.data,
    columns=iris.feature_names
)

df['species'] = iris.target

df['species_name'] = df['species'].map({
    0: 'setosa',
    1: 'versicolor',
    2: 'virginica'
})

# --------------------------------------------------------------
# Explore Dataset

print("=" * 50)
print("IRIS DATASET - EXPLORATION")
print("=" * 50)

print("\n[ First 5 rows ]")
print(df.head())

print("\n[ Shape ]")
print(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

print("\n[ Data Types ]")
print(df.dtypes)

print("\n[ Basic Statistics ]")
print(df.describe())

print("\n[ Class Distribution ]")
print(df['species_name'].value_counts())

print("\n[ Missing Values ]")
print(df.isnull().sum())

print("\n" + "=" * 50)
print("EDA Complete!")
print("=" * 50)

#-------------------------------------------------------------
# preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = df[['sepal length (cm)', 'sepal width (cm)',
        'petal length (cm)', 'petal width (cm)']]
y = df['species']

print("=" * 50)
print("PREPROCESSING")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    shuffle=True,
    random_state=42
)

print(f"\n[ Split Result ]")
print(f"Training samples : {X_train.shape[0]}")
print(f"Testing samples  : {X_test.shape[0]}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\n[ Before Scaling - First Row ]")
print(f"{X_train.iloc[0].values}")

print(f"\n[ After Scaling - First Row ]")
print(f"{X_train_scaled[0]}")

print("\n" + "=" * 50)
print("Preprocessing Complete!")
print("=" * 50)

#-----------------------------------------------------------
# Build and train KNN

from sklearn.neighbors import KNeighborsClassifier

print("=" * 50)
print("MODEL TRAINING")
print("=" * 50)

model = KNeighborsClassifier(n_neighbors=5)

model.fit(X_train_scaled, y_train)
print("\nModel trained successfully!")

predictions = model.predict(X_test_scaled)

print(f"\n[ Sample Predictions vs Actual ]")
print(f"{'Predicted':<12} {'Actual':<12} {'Correct?'}")
print("-" * 35)

for i in range(10):
    predicted = iris.target_names[predictions[i]]
    actual    = iris.target_names[y_test.iloc[i]]
    correct   = "true" if predictions[i] == y_test.iloc[i] else "false"
    print(f"{predicted:<12} {actual:<12} {correct}")

print("\n" + "=" * 50)
print("Training Complete!")
print("=" * 50)

#--------------------------------------------------------------------------
# Evaluation
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score
)
import seaborn as sns
import matplotlib.pyplot as plt

print("=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

accuracy = model.score(X_test_scaled, y_test)
print(f"\n[ Accuracy ]")
print(f"{accuracy * 100:.2f}%")
      
f1 = f1_score(y_test, predictions, average='weighted')
print(f"\n[ F1 Score ]")
print(f"{f1:.4f}")

print(f"\n[ Classification Report ]")
print(classification_report(
    y_test,
    predictions,
    target_names=iris.target_names
))

cm = confusion_matrix(y_test, predictions)

print(f"[ Confusion Matrix ]")
print(cm)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)
plt.title('Confusion Matrix — KNN (k=5)')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()

print("\n" + "=" * 50)
print("Evaluation Complete!")
print("Confusion matrix saved as confusion_matrix.png")
print("=" * 50)