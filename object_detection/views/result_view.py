from django.shortcuts import get_object_or_404, render

from core.models import Prediction


def result_view(request, pk):
    prediction = get_object_or_404(Prediction, pk=pk)
    history = Prediction.objects.order_by("-created_at", "-pk")[:10]
    return render(request, "object_detection/result.html", {
        "prediction": prediction,
        "history": history,
    })
