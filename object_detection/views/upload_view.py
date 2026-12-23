from django import forms
from django.db import transaction
from django.http import HttpResponseBadRequest
from django.shortcuts import redirect, render
from django.views.decorators.http import require_http_methods

from core.ml.classifi import classify_image
from core.models import Prediction


@require_http_methods(["GET", "POST"])
def upload_view(request):
    image = request.FILES.get("image")
    if request.method != "POST" or not image:
        return render(request, "object_detection/upload.html")

    try:
        image = forms.ImageField().clean(image)
    except forms.ValidationError:
        return HttpResponseBadRequest("Please upload a valid image.")

    prediction = Prediction(image=image)
    try:
        with transaction.atomic():
            prediction.save()
            label, confidence = classify_image(prediction.image.path)
            prediction.label = label
            prediction.confidence = confidence
            prediction.save(update_fields=["label", "confidence"])
    except Exception:
        if prediction.pk:
            prediction.image.delete(save=False)
        raise

    return redirect("result", pk=prediction.pk)
