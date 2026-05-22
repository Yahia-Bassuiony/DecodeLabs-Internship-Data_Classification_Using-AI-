# Data Classification Using AI 🤖

> Project 2 — DecodeLabs Industrial Training | Batch 2026

A supervised learning model that classifies Iris flowers using KNN algorithm.
Demonstrates the full ML pipeline: EDA → Preprocessing → Training → Evaluation.

---

## Results

| Metric | Score |
|--------|-------|
| Accuracy | 100% |
| F1 Score | 1.0 |
| Algorithm | KNN (k=5) |
| Dataset | Iris (150 samples) |

---

## Project Structure

```
CLASSIFICATION_PROJECT/
├── classifier.py          # Main ML pipeline
├── confusion_matrix.png   # Auto-generated evaluation chart
├── requirements.txt       # Dependencies
├── .gitignore             # Files to ignore in Git
└── README.md              # Project documentation
```

---

## Pipeline

```
INPUT          →    PROCESS           →    OUTPUT
────────────        ──────────────────      ──────────────────
Iris Dataset        Shuffle                 Confusion Matrix
150 samples         Train-Test Split        F1 Score
4 features          StandardScaler          100% Accuracy
3 classes           KNN Algorithm
```

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/your-username/classification-project.git

# 2. Navigate to project folder
cd classification-project

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the classifier
python classifier.py
```

---

## Expected Output

```
==================================================
IRIS DATASET - EXPLORATION
==================================================
Rows: 150 | Columns: 6
Class Distribution:
  setosa       50
  versicolor   50
  virginica    50

==================================================
PREPROCESSING
==================================================
Training samples : 120
Testing samples  : 30

==================================================
MODEL EVALUATION
==================================================
Accuracy : 100.00%
F1 Score : 1.0000

Confusion Matrix:
[[10  0  0]
 [ 0  9  0]
 [ 0  0 11]]
```
## Results photo



![Recommendation Results](confusion_matrix.png)
---

## Key Concepts

| Concept | Implementation |
|---------|---------------|
| Supervised Learning | KNN Classification |
| Data Splitting | 80% Train / 20% Test |
| Feature Scaling | StandardScaler (Mean=0, Var=1) |
| Evaluation | Confusion Matrix + F1 Score |
| Bias Prevention | Shuffle + random_state=42 |

---

## Why F1 Score over Accuracy?

```
Accuracy alone can lie on imbalanced datasets.
F1 Score balances Precision and Recall.
Since Iris is balanced (50/50/50), both agree here.
But in real projects — always check F1!
```

---

## Author

**Yahia** — NLP Engineer & AI Graduate
Faculty of Artificial Intelligence, Kafr El-Sheikh University (2023)

---

## License

MIT License
