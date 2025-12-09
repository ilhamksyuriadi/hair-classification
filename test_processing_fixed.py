"""
Test preprocessing with ImageNet normalization (the correct method!)
Run it with: python test_preprocessing_fixed.py
"""

from io import BytesIO
from urllib import request
from PIL import Image
import numpy as np
import onnxruntime as ort

def download_image(url):
    with request.urlopen(url) as resp:
        buffer = resp.read()
    stream = BytesIO(buffer)
    img = Image.open(stream)
    return img

def prepare_image(img, target_size):
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize(target_size, Image.NEAREST)
    return img

# Load model
model_path = 'hair_classifier_v1.onnx'
session = ort.InferenceSession(model_path)
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# Target size from your output
target_size = (200, 200)

# Download and prepare image
url = 'https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg'
img = download_image(url)
img = prepare_image(img, target_size)

# Convert to numpy array
x = np.array(img, dtype='float32')  # Keep as float32
print(f"Original first pixel R value (0-255): {x[0, 0, 0]}")

# ImageNet normalization (this is the correct preprocessing!)
x = x / 255.0

# ImageNet mean and std values
mean = np.array([0.485, 0.456, 0.406], dtype='float32')  # Force float32
std = np.array([0.229, 0.224, 0.225], dtype='float32')   # Force float32

x = (x - mean) / std

print(f"\n✓ ANSWER Q3: First pixel R = {x[0, 0, 0]:.3f}")

# Prepare for model
X = np.expand_dims(x, axis=0).transpose(0, 3, 1, 2)
X = X.astype('float32')  # Ensure float32

# Run inference
outputs = session.run([output_name], {input_name: X})
prediction = outputs[0][0][0]

print(f"✓ ANSWER Q4: Model output = {prediction:.2f}")

print("\n" + "="*60)
print("FINAL ANSWERS:")
print("="*60)
print(f"Q2: Target size = 200x200")
print(f"Q3: First pixel R = {x[0, 0, 0]:.3f}")
print(f"Q4: Model output = {prediction:.2f}")
print("="*60)