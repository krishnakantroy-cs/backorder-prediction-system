from django.shortcuts import render
import pickle
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, 'predictor', 'model.pkl')

model = pickle.load(open(model_path, "rb"))

def predict(request):
    prediction = None
    probability = None

    if request.method == "POST":
        try:
            data = [
                float(request.POST.get("national_inv")),
                float(request.POST.get("lead_time")),
                0,
                float(request.POST.get("forecast_3_month")),
                0, 0, 0,
                float(request.POST.get("sales_1_month")),
                0, 0, 0, 0,
                0, 0, 0, 0, 0, 0,
                0, 0, 0
            ]

            proba = model.predict_proba([data])[0][1]  # probability
            prediction = 1 if proba > 0.5 else 0
            probability = round(proba * 100, 2)

        except Exception as e:
            print(e)
            prediction = None
            probability = None

    return render(request, "index.html", {
    "prediction": prediction,
    "probability": probability,
    "inv": request.POST.get("national_inv"),
    "forecast": request.POST.get("forecast_3_month"),
    "sales": request.POST.get("sales_1_month")
})