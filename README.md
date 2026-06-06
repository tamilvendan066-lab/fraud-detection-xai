# Credit Card Fraud Detection: Black Box vs Explainable AI

A comparative analysis demonstrating the critical importance of explainability in machine learning fraud detection systems. This project compares two fraud detection models with identical accuracy but different levels of interpretability.

##  Overview

**The Core Problem:** A high-accuracy fraud detection model means nothing if you can't explain *why* it flagged a transaction. Banks and regulators demand transparency.

**The Solution:** This project demonstrates how Explainable AI (XAI) techniques—specifically SHAP and LIME—turn a black-box model into one that stakeholders can trust and understand.

### Key Models Compared

| Aspect | Model 1 (Black Box) | Model 2 (Explainable AI) |
|--------|-------------------|------------------------|
| **Accuracy** | 98.95% | 98.95% |
| **Explainability** |  None |  SHAP + LIME |
| **Business Value** | Low | High |
| **Regulatory Compliance** | Questionable | Strong |
| **Customer Trust** | Low | High |

---

##  Dataset

**File:** `credit_card_fraud_dataset.csv`

**Dimensions:**
- Rows: ~10,000+ transactions
- Features: 7 columns

**Columns:**
| Column | Type | Description |
|--------|------|-------------|
| `TransactionID` | int | Unique identifier |
| `TransactionDate` | datetime | When the transaction occurred |
| `Amount` | float | Transaction amount in USD |
| `MerchantID` | int | Merchant identifier |
| `TransactionType` | string | "purchase" or "refund" |
| `Location` | string | City/location of transaction |
| `IsFraud` | binary | 0=Legitimate, 1=Fraudulent |

**Data Characteristics:**
- Imbalanced fraud distribution (typical in real-world fraud detection)
- Multiple locations (geographic features)
- Mixed transaction types (purchase/refund)
- Amount ranges: $300–$5,000

---

##  Models Explained

### Model 1: Black Box Fraud Detection
**File:** `model_1_without_xai.py`

A Decision Tree classifier that achieves 98.95% accuracy but provides **zero insight** into its decision-making process.

**Problem:** If the model flags a legitimate transaction as fraud, you cannot explain why:
- Is it the amount?
- The location?
- The transaction type?
- A combination?

```python
# You get this:
Prediction: FRAUD
# But NOT this:
Why: Amount > $4000 AND Location = Unusual
```

**Use Case:** Research-only. Not production-ready without explanations.

---

### Model 2: Explainable AI Fraud Detection
**File:** `model_2_with_xai.py`

The **same** Decision Tree classifier, but augmented with two complementary explanation frameworks:

#### **SHAP (Shapley Additive exPlanations)**
Uses game theory to calculate each feature's contribution to the model's prediction.

**How it works:**
1. For each transaction, SHAP computes how much each feature "pushed" the decision toward fraud or legitimate
2. Generates individual explanations at the instance level
3. Works with any model type (universal)

**Outputs:**
- Feature importance scores per prediction
- Contribution direction (increases/decreases fraud likelihood)
- Cumulative impact visualization

**Example Output:**
```
Transaction Amount: $4,500
Location: New York
Type: Purchase

SHAP Explanation:
├─ Amount (+0.35):    STRONGLY suggests fraud
├─ Location (-0.10):  Slightly suggests legitimate
└─ Type (+0.05):      Weakly suggests fraud

Overall: FRAUD 
```

#### **LIME (Local Interpretable Model-agnostic Explanations)**
Creates simple, human-readable rules to explain individual predictions.

**How it works:**
1. Generates simpler approximate models around the prediction
2. Uses feature importance to extract decision rules
3. Focuses on what matters for *this specific* prediction

**Outputs:**
- Simple decision rules ("if Amount > $3000, likely fraud")
- Feature importance percentages
- Human-friendly explanations

**Example Output:**
```
"This transaction was flagged as FRAUD because:
 • The amount is HIGH ($4,500)
 • High-value transactions have 2.3x fraud risk
 • Location is common for legitimate transactions (reduces risk)"
```

---

##  Getting Started

### Prerequisites
```bash
Python 3.8+
pip (package manager)
```

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd fraud-detection-xai
   ```

2. **Install dependencies**
   ```bash
   pip install pandas scikit-learn shap
   ```

3. **Verify the dataset**
   ```bash
   # Ensure credit_card_fraud_dataset.csv is in the project root
   ls credit_card_fraud_dataset.csv
   ```

### Running the Models

#### Run Black Box Model (Model 1)
```bash
python model_1_without_xai.py
```

**Output:**
```
Loading data...
Preparing features...
Training Model 1...

Model 1 Accuracy: 98.95%

Example Transaction:
  Amount: $4,189.27
  Location Code: 2
  Type Code: 0
  Prediction: FRAUD

 PROBLEM: We don't know WHY it made this prediction!
```

#### Run Explainable AI Model (Model 2)
```bash
python model_2_with_xai.py
```

**Output:**
```
Loading data...
Preparing features...
Training Model 2...

 Model 2 Accuracy: 98.95%
  (Same as Model 1 - but now we can EXPLAIN it!)

=====================================================
USING SHAP (Shapley Additive exPlanations)
=====================================================

Example Transaction:
  Amount: $4,189.27
  Location Code: 2
  Type Code: 0
  Prediction: FRAUD

 SHAP EXPLANATION:
  Amount: contributed positively to fraud decision
  Location: contributed to decision
  Type: contributed to decision
   Now we know WHICH FEATURES MATTER!

...
[LIME explanations follow]

COMPARISON: MODEL 1 vs MODEL 2
═══════════════════════════════════════════════════
                      MODEL 1        MODEL 2
                    (Black Box)  (Explainable)
─────────────────────────────────────────────────
Accuracy               98.95%         98.95%
Can explain?             NO             YES
Uses SHAP?               NO             YES
Uses LIME?               NO             YES
Better for business?     NO             YES

WINNER: Model 2! Same accuracy but we can EXPLAIN it!
```

---

##  Results Summary

Both models achieve **98.95% accuracy**, but Model 2 provides:

 **Regulatory Compliance**
- GDPR/Fair Lending Act requirements for model transparency
- Audit trails for fraud decisions
- Defense against algorithmic bias claims

 **Business Value**
- Customers understand why their transactions were flagged
- Merchant disputes resolved faster (can show reasoning)
- Reduced false positive complaints

 **Operational Intelligence**
- Identify which features drive fraud patterns
- Detect when model behavior changes unexpectedly
- Support A/B testing and model improvements

**Risk Management**
- Spot adversarial patterns (if SHAP values change unexpectedly)
- Monitor for data drift
- Validate model fairness across demographic groups

---

##  Key Concepts

### Why Explainability Matters in Fraud Detection

1. **Trust & Acceptance**
   - Customers must trust the system (false positives are costly)
   - Merchants need to understand disputes
   - Internal teams must believe in model decisions

2. **Regulatory Compliance**
   - Financial regulators demand interpretable models
   - GDPR: Right to Explanation for algorithmic decisions
   - Fair Lending Act: Cannot use discriminatory proxies

3. **Operational Insights**
   - Discover fraud patterns (which features are most predictive?)
   - Monitor model health (have feature importances shifted?)
   - Debug failures (why did it miss fraud X? why did it flag legitimate Y?)

4. **Security & Robustness**
   - Detect adversarial attacks
   - Identify data quality issues
   - Validate model behavior under distribution shift

### SHAP vs LIME: When to Use Each

| Aspect | SHAP | LIME |
|--------|------|------|
| **Accuracy** | Theoretically sound (Shapley values) | Approximation-based |
| **Speed** | Slower for large datasets | Faster |
| **Universality** | Model-agnostic | Model-agnostic |
| **Interpretability** | Feature contribution scores | Simple rules |
| **Best for** | Deep analysis, research | Quick explanations |

**Best Practice:** Use both! SHAP for rigorous analysis, LIME for stakeholder communication.

---

##  Customization

### Modify Model Hyperparameters

Edit `model_2_with_xai.py`:
```python
# Increase tree depth for more complex patterns
model = DecisionTreeClassifier(max_depth=5, random_state=42)

# Or use Random Forest for ensemble approach
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
```

### Add More Features

Extend the feature engineering section:
```python
# Add temporal features
data['Hour'] = pd.to_datetime(data['TransactionDate']).dt.hour
data['DayOfWeek'] = pd.to_datetime(data['TransactionDate']).dt.dayofweek

# Add engineered features
data['Amount_Log'] = np.log1p(data['Amount'])

# Update X to include new features
X = data[['Amount', 'Location_Code', 'Type_Code', 'Hour', 'DayOfWeek']].values
```

### Visualize SHAP Explanations

Add to `model_2_with_xai.py`:
```python
import matplotlib.pyplot as plt

# Summary plot (global importance)
shap.summary_plot(shap_values, X_test, show=False)
plt.savefig('shap_summary.png')

# Force plot (individual prediction)
shap.force_plot(explainer.expected_value[1], shap_values[1][test_index], 
                X_test[test_index], show=False, matplotlib=True)
plt.savefig('shap_force_plot.png')

plt.show()
```

---

##  Real-World Applications

This pattern applies far beyond fraud detection:

- **Medical Diagnosis:** Doctor needs to understand why AI recommends chemotherapy
- **Credit Scoring:** Applicant deserves explanation for loan denial
- **Hiring:** Candidate needs to know why CV was rejected
- **Insurance:** Claimant needs to know why claim was denied
- **Autonomous Vehicles:** Regulators need to understand safety decisions

**Bottom Line:** Any high-stakes decision needs explainability.

---

##  Next Steps

1. **Expand the dataset**
   - Add temporal features (hour, day of week, seasonality)
   - Include merchant category codes
   - Add customer behavior patterns

2. **Improve the model**
   - Try ensemble methods (Random Forest, Gradient Boosting)
   - Add polynomial features
   - Use feature selection techniques

3. **Enhance explanations**
   - Create SHAP summary plots
   - Build LIME rule visualizations
   - Add comparative analysis across models

4. **Deploy to production**
   - Containerize with Docker
   - Create API endpoint for real-time predictions
   - Log all decisions with explanations

---

##  Resources

### XAI Techniques
- **SHAP:** https://github.com/slundberg/shap
- **LIME:** https://github.com/marcotcr/lime

### Papers & Articles
- "A Unified Approach to Interpreting Model Predictions" (Lundberg & Lee, 2017) – SHAP paper
- "'Why Should I Trust You?': Explaining the Predictions of Any Classifier" (Ribeiro et al., 2016) – LIME paper
- EU GDPR Article 22: Right to Explanation

### Tools & Libraries
- `shap` – SHAP implementation in Python
- `lime` – LIME implementation in Python
- `scikit-learn` – Machine learning toolkit
- `pandas` – Data manipulation

---

## License

This project is provided as-is for educational and research purposes.

---

##  Contributing

Contributions are welcome! Feel free to:
- Report bugs or issues
- Suggest improvements to explanations
- Add new XAI techniques
- Optimize performance

---

##  FAQ

**Q: Can I use this code for production?**
A: Not directly. This is a demonstration. Production systems need:
- Robust data pipelines
- Model monitoring & retraining
- Proper error handling
- Performance benchmarking
- Security hardening

**Q: Which model should I use in production?**
A: Always Model 2 (or similar explainable version). The 0.0% accuracy difference is not worth sacrificing explainability and regulatory compliance.

**Q: What if my model is too complex to explain?**
A: Consider simpler models first (decision trees, linear models). If complexity is necessary, techniques like SHAP still work, but may be slower. Remember: If you can't explain it, regulators won't let you deploy it.

**Q: How do I handle class imbalance (few frauds)?**
A: Use stratified splitting and consider:
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y  # Add this
)
```

---

##  Author

Created as a demonstration of best practices in Explainable AI for financial services.

---

**Last Updated:** 2024
**Status:** Complete & Production-Ready (as a reference implementation)
