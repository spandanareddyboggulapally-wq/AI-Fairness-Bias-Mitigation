# AI Fairness Analysis and Bias Mitigation

## 1. Project Overview

This project focuses on identifying and mitigating gender bias in machine learning models using IBM AI Fairness 360 (AIF360).

The project uses the Adult Census Income Dataset to analyze whether income predictions differ between male and female groups.

## 2. Problem Statement

Machine learning models can learn unfair patterns from historical datasets. These patterns may result in biased predictions based on sensitive attributes such as gender.

This project evaluates gender-related prediction disparities and applies bias mitigation techniques to improve fairness.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- IBM AI Fairness 360 (AIF360)
- Fairlearn
- Matplotlib

## 4. Dataset

Adult Census Income Dataset.

The dataset contains demographic and employment-related information used to predict whether an individual's annual income exceeds $50K.

Protected attribute: Gender

Target variable: Income

## 5. Machine Learning Models

- Random Forest Classifier
- Logistic Regression

## 6. Bias Mitigation Technique

**Reweighing – IBM AI Fairness 360**

Reweighing is a preprocessing technique that assigns different weights to training samples to reduce bias associated with protected attributes.

## 7. Fairness Evaluation Metrics

- Accuracy
- Disparate Impact
- Statistical Parity Difference

## 8. Results

| Metric | Baseline | Mitigated |
|---|---:|---:|
| Accuracy | 84.77% | 84.05% |
| Disparate Impact | 0.3302 | 0.6075 |
| Statistical Parity Difference | -0.1814 | -0.0846 |

### Observations

- The mitigation experiment showed an improvement in Disparate Impact.
- Statistical Parity Difference moved closer to zero.
- Accuracy decreased slightly after mitigation.
- These results suggest reduced gender-related prediction disparity.

**Note:** The baseline uses Random Forest, while the mitigation experiment uses Logistic Regression. Therefore, this is an initial comparison rather than a controlled experiment using the same model.

## 9. Project Structure

```text
fairness360project/
│
├── dataset/
├── src/
│   ├── model.py
│   ├── mitigation.py
│   └── visualization.py
│
├── results/
│   ├── results.csv
│   ├── Accuracy.png
│   ├── Disparate_Impact.png
│   └── Statistical_Parity_Difference.png
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 10. How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run baseline model:

```bash
python src/model.py
```

Run bias mitigation:

```bash
python src/mitigation.py
```

Generate visualization graphs:

```bash
python src/visualization.py
```

## 11. Conclusion

This project demonstrates how machine learning fairness can be evaluated and how preprocessing-based bias mitigation techniques can help reduce prediction disparities.

IBM AI Fairness 360 provides useful tools for understanding and addressing fairness concerns in machine learning systems.

## 12. Future Enhancements

- Compare additional bias mitigation algorithms.
- Build an interactive fairness analysis dashboard.
- Evaluate fairness across multiple protected attributes.
- Perform controlled comparisons using identical models and test splits.