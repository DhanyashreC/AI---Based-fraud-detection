# AI-Based Fraud Detection

This project is a machine learning-based system for detecting fraudulent credit card transactions using the Random Forest algorithm.

It uses real-world transaction data and evaluates model performance using standard metrics.

---

## Features

- Detects fraudulent transactions
- Uses Random Forest Classifier
- Handles imbalanced datasets
- Generates confusion matrix and performance metrics
- Saves trained model for future use

---

## Dataset

This project uses the Credit Card Fraud Detection dataset from Kaggle.

- Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Total Samples: 284,807
- Features: 31
- Target Column: Class (0 = Normal, 1 = Fraud)

---

## Requirements

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```
## Requirements

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```
Installation

Follow these steps to set up the project.

1.Clone the repository:
```bash
git clone https://github.com/YourUsername/AI-Based-Fraud-Detection.git
```
2.Go to the project folder:
```bash
cd AI-Based-Fraud-Detection
```
3.Place creditcard.csv in this folder.

## Usage
1.Train the model:
```bash
python MachineLearningModels.py
```
This will:

-Train the Random Forest model
-Save the trained model as model.pkl
-Display the confusion matrix


2.Evaluate the model
```bash
python evaluate_model.py
```
This will show:

-Accuracy
-Precision
-Recall
-AUC Score
-Classification report
-Use the trained model for prediction (optional):
-The saved model (model.pkl) can be reused to predict new transaction data.


Project Structure
AI-Based-Fraud-Detection/
│
├── MachineLearningModels.py
├── evaluate_model.py
├── creditcard.csv
├── model.pkl
└── README.md


## Results

The trained Random Forest model successfully detects fraudulent transactions and achieves high accuracy on the dataset.

A confusion matrix is generated to visualize the model performance.

---

## Future Work

- Improve model performance using advanced techniques
- Handle class imbalance using SMOTE
- Add deep learning models
- Deploy as a web application

## License

This project is for educational purposes only.
