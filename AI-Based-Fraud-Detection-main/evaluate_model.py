import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# Load trained model
model = joblib.load("model.pkl")

# Load test dataset
data = pd.read_csv("test_data.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

# Make predictions
y_pred = model.predict(X)

# Print evaluation report
print("Model Evaluation Report:\n")
print(classification_report(y, y_pred))

# Confusion matrix
cm = confusion_matrix(y, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Fraud Detection Confusion Matrix")
plt.show()
