import io
from PIL import Image
from locust import HttpUser, task, between


def create_sample_image_bytes() -> bytes:
    img = Image.new("RGB", (224, 224), color=(88, 138, 62))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


SAMPLE_IMAGE = create_sample_image_bytes()


class LeafPredictionUser(HttpUser):
    wait_time = between(0.5, 1.5)

    @task(1)
    def check_health(self):
        self.client.get("/health")

    @task(4)
    def predict_leaf(self):
        files = {"file": ("test_leaf.jpg", SAMPLE_IMAGE, "image/jpeg")}
        self.client.post("/predict", files=files)
