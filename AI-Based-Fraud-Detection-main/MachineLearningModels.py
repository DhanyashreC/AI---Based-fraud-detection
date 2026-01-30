import pandas as pd
import seaborn as sns
import plotly.express as px
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import classification_report
import sklearn.metrics as mt
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import joblib


all_performances = pd.DataFrame()
list_clf_name = []
list_pred = []
list_model = []

def fit_model(model, X_train, y_train):
    X_model = model.fit(X_train,y_train)
    return X_model

def add_list(name, model, y_pred):
    global list_clf_name, list_pred, list_model, list_x_test
    list_clf_name.append(name)
    list_model.append(model)
    list_pred.append(y_pred)


def add_all_performances(name, precision, recall, f1_score, AUC):
    global all_performances
    models = pd.DataFrame([[name, precision, recall, f1_score, AUC]],
                         columns=["model_name","precision", "recall", "f1_score", "AUC"])
    all_performances = all_performances.append(models, ignore_index=True)
    all_performances= all_performances.drop_duplicates()
      
    
def calculate_scores(X_train, X_test, y_train, y_test, y_pred, name, model):
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = mt.precision_score(y_test,y_pred)
    recall = mt.recall_score(y_test,y_pred)
    f1_score= mt.f1_score(y_test, y_pred)
    AUC = roc_auc_score(y_test, y_pred)
    
    add_list(name, model, y_pred)
    add_all_performances(name, precision, recall, f1_score, AUC)
    #print(all_performances.sort_values(by=['f1_score'], ascending=False))
    

def model_performance(model, X_train, X_test, y_train, y_test, technique_name):

    name = model.__class__.__name__ + "_" + technique_name

    # Train model
    x_model = fit_model(model, X_train, y_train)

    # Predict
    y_pred = x_model.predict(X_test)

    print("***** " + name + " DONE *****")

    # Save trained model
    joblib.dump(x_model, "model.pkl")
    print("Model saved as model.pkl")

    # Calculate performance
    calculate_scores(X_train, X_test, y_train, y_test, y_pred, name, model)

    
    
def display_all_confusion_matrices(y_test):

    if len(list_pred) == 0:
        print("No predictions available.")
        return

    # Use first model only
    y_pred = list_pred[0]

    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)

    disp.plot(cmap="Blues")

    plt.title("Fraud Detection Confusion Matrix")

    plt.show()

if __name__ == "__main__":

    # Load dataset
    data = pd.read_csv("small_creditcard.csv")

    X = data.drop("Class", axis=1)
    y = data["Class"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Import model
    from sklearn.ensemble import RandomForestClassifier

    model = RandomForestClassifier(n_estimators=20, random_state=42)

    # Train + Save + Evaluate
    model_performance(
        model,
        X_train,
        X_test,
        y_train,
        y_test,
        "Baseline"
    )

    # Show confusion matrix
    display_all_confusion_matrices(y_test)
