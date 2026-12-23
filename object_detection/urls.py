from django.urls import path

from .views import history_view, result_view, upload_view

urlpatterns = [
    path("", upload_view, name="upload"),
    path("result/<int:pk>/", result_view, name="result"),
    path("history/", history_view, name="history"),
]
