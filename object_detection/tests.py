from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase
from django.urls import reverse
from PIL import Image

from core.models import Prediction


def photo():
    data = BytesIO()
    Image.new("RGB", (24, 24), "orange").save(data, "PNG")
    return SimpleUploadedFile("pet.png", data.getvalue(), content_type="image/png")


class PredictionTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.media = Path(folder.name)
        settings = self.settings(MEDIA_ROOT=folder.name)
        settings.enable()
        self.addCleanup(settings.disable)

    def test_upload_form(self):
        response = self.client.get("/")
        self.assertTemplateUsed(response, "object_detection/upload.html")
        for field in ('method="post"', 'enctype="multipart/form-data"',
                      'name="csrfmiddlewaretoken"', 'name="image"', 'accept="image/*"'):
            self.assertContains(response, field)
        self.assertContains(self.client.get("/history/"), "No predictions yet")
        self.assertEqual(Client(enforce_csrf_checks=True).post("/", {"image": photo()}).status_code, 403)

    def test_missing_or_invalid_image(self):
        self.assertTemplateUsed(self.client.post("/"), "object_detection/upload.html")
        bad = SimpleUploadedFile("fake.jpg", b"not an image", content_type="image/jpeg")
        self.assertEqual(self.client.post("/", {"image": bad}).status_code, 400)
        self.assertFalse(Prediction.objects.exists())

    @patch("object_detection.views.upload_view.classify_image", return_value=("Cat", 0.78))
    def test_save_redirect_and_refresh(self, classify):
        response = self.client.post("/", {"image": photo()})
        prediction = Prediction.objects.get()
        classify.assert_called_once_with(prediction.image.path)
        self.assertTrue(Path(prediction.image.path).is_file())
        self.assertRedirects(response, f"/result/{prediction.pk}/")
        result = self.client.get(response.url)
        self.assertTemplateUsed(result, "object_detection/result.html")
        self.assertEqual(result.context["prediction"], prediction)
        self.assertContains(result, prediction.image.url)
        self.assertContains(result, "Cat")
        self.assertContains(result, "78%")
        self.assertContains(result, 'href="/"')
        self.assertEqual(Prediction.objects.count(), 1)
        self.assertEqual(classify.call_count, 1)

    def test_history_limit_order_and_404(self):
        for _ in range(12):
            Prediction.objects.create(image="uploads/sample.png", label="Dog", confidence=0.9)
        rows = list(Prediction.objects.order_by("-created_at", "-pk"))
        result = self.client.get(reverse("result", kwargs={"pk": rows[-1].pk}))
        self.assertEqual(result.context["prediction"], rows[-1])
        self.assertEqual(list(result.context["history"]), rows[:10])
        self.assertEqual(list(self.client.get(reverse("history")).context["history"]), rows)
        self.assertEqual(self.client.get("/result/9999/").status_code, 404)

    @patch("object_detection.views.upload_view.classify_image", side_effect=RuntimeError("Failed"))
    def test_failed_prediction_leaves_no_image_or_row(self, classify):
        with self.assertRaises(RuntimeError):
            self.client.post("/", {"image": photo()})
        self.assertFalse(Prediction.objects.exists())
        self.assertFalse(list(self.media.rglob("*.png")))
