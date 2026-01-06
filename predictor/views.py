import pickle
import numpy as np
from django.shortcuts import render
import os
from django.conf import settings

# Load model once
model_path = os.path.join(settings.BASE_DIR, 'model', 'height_pred_linear.pkl')

with open(model_path, 'rb') as file:
    model = pickle.load(file)

def home(request):
    prediction = None

    if request.method == 'POST':
        weight = float(request.POST.get('weight'))
        prediction = model.predict(np.array([[weight]]))[0]

    return render(request, 'index.html', {'prediction': prediction})
