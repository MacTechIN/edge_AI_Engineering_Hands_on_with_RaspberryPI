import urllib.request
import os

url = "https://storage.googleapis.com/mediapipe-assets/face_detection_short_range.tflite"
output = "model.tflite"

print(f"Downloading from {url}...")
try:
    urllib.request.urlretrieve(url, output)
    size = os.path.getsize(output)
    print(f"✅ Download complete! File size: {size} bytes")
except Exception as e:
    print(f"❌ Download failed: {e}")
