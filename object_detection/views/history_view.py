from django.shortcuts import render

from core.models import Prediction


def history_view(request):
    history = Prediction.objects.order_by("-created_at", "-pk")
    return render(request, "object_detection/history.html", {"history": history})
