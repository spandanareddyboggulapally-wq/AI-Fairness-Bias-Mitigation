# AI Fairness Analysis and Bias Mitigation

## Project Overview
This project analyzes bias in machine learning predictions using IBM AI Fairness 360 (AIF360).

It uses the Adult Census Income dataset to study whether income predictions differ based on gender.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- IBM AI Fairness 360
- Fairlearn
- Matplotlib

## Dataset
Adult Census Income Dataset from UCI Machine Learning Repository.

## Models and Techniques
- Random Forest Classifier
- Logistic Regression
- Reweighing Bias Mitigation

## Fairness Metrics
- Disparate Impact
- Statistical Parity Difference
- Accuracy

## Project Structure
```text
fairness360project/
│
├── dataset/
├── src/
│   ├── model.py
│   └── mitigation.py
├── results/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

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

## Objective
To identify potential gender bias in machine learning predictions and evaluate whether preprocessing-based mitigation can reduce disparities.