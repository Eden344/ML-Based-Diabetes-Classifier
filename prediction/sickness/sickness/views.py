import os
import joblib
import pandas as pd
from django.shortcuts import render
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from django.conf import settings


# Constants
MODEL_PATH = 'diabetes_model.joblib'
DATA_PATH = os.path.join(settings.DATA_DIR, 'diabetes.csv')


def load_model():
    """Load or train the model"""
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        data = pd.read_csv(DATA_PATH)
        x = data.drop("Outcome", axis=1)
        y = data['Outcome']

        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
        model = LogisticRegression(max_iter=1000)
        model.fit(x_train, y_train)

        # Save the model for future use
        joblib.dump(model, MODEL_PATH)

        # Calculate and print accuracy (for debugging)
        accuracy = model.score(x_test, y_test)
        print(f"Model trained with accuracy: {accuracy:.2f}")

    return model


def home(request):
    return render(request, 'home.html')


def predict(request):
    return render(request, 'predict.html')


def result(request):
    # Initialize variables
    result2 = ""
    error = None

    try:
        # Get form data
        form_data = {
            'Pregnancies': float(request.GET.get('n1', 0)),
            'Glucose': float(request.GET.get('n2', 0)),
            'BloodPressure': float(request.GET.get('n3', 0)),
            'SkinThickness': float(request.GET.get('n4', 0)),
            'Insulin': float(request.GET.get('n5', 0)),
            'BMI': float(request.GET.get('n6', 0)),
            'DiabetesPedigreeFunction': float(request.GET.get('n7', 0)),
            'Age': float(request.GET.get('n8', 0))
        }

        # Load model
        model = load_model()

        # Prepare input data in correct order
        input_data = [[
            form_data['Pregnancies'],
            form_data['Glucose'],
            form_data['BloodPressure'],
            form_data['SkinThickness'],
            form_data['Insulin'],
            form_data['BMI'],
            form_data['DiabetesPedigreeFunction'],
            form_data['Age']
        ]]

        # Make prediction
        prediction = model.predict(input_data)[0]
        result2 = "Positive" if prediction == 1 else "Negative"

    except ValueError as e:
        error = f"Invalid input: {str(e)}"
    except Exception as e:
        error = f"An error occurred: {str(e)}"

    return render(request, 'predict.html', {
        "result2": result2,
        "error": error,
        "form_data": form_data if 'form_data' in locals() else None
    })