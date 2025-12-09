"""
This script answers Questions 1-4 of the homework
Run it with: python test_model.py
"""

from io import BytesIO
from urllib import request
from PIL import Image
import numpy as np
import onnxruntime as ort

def download_image(url):
    """Download image from URL"""
    with request.urlopen(url) as resp:
        buffer = resp.read()
    stream = BytesIO(buffer)
    img = Image.open(stream)
    return img

def prepare_image(img, target_size):
    """Resize image to target size"""
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize(target_size, Image.NEAREST)
    return img

# ============================================
# QUESTION 1: Find the output node name
# ============================================
print("=" * 60)
print("QUESTION 1: Output Node Name")
print("=" * 60)

model_path = 'hair_classifier_v1.onnx'
session = ort.InferenceSession(model_path)

print("\nInput details:")
for input in session.get_inputs():
    print(f"  Name: {input.name}")
    print(f"  Shape: {input.shape}")
    print(f"  Type: {input.type}")

print("\nOutput details:")
for output in session.get_outputs():
    print(f"  Name: {output.name}")  # <-- This is the answer to Q1!
    print(f"  Shape: {output.shape}")
    print(f"  Type: {output.type}")

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print(f"\n✓ ANSWER Q1: The output name is '{output_name}'")

# ============================================
# QUESTION 2: Target size
# ============================================
print("\n" + "=" * 60)
print("QUESTION 2: Target Size")
print("=" * 60)

input_shape = session.get_inputs()[0].shape
print(f"\nModel input shape: {input_shape}")

# The shape is typically [batch, channels, height, width] or [batch, height, width, channels]
if len(input_shape) == 4:
    if input_shape[1] == 3:  # NCHW format
        target_size = (input_shape[2], input_shape[3])
    else:  # NHWC format
        target_size = (input_shape[1], input_shape[2])
    print(f"✓ ANSWER Q2: Target size is {target_size[0]}x{target_size[1]}")
else:
    print("Could not determine target size automatically")
    target_size = (256, 256)  # Default guess

# ============================================
# QUESTION 3: First pixel value after preprocessing
# ============================================
print("\n" + "=" * 60)
print("QUESTION 3: First Pixel R Channel Value")
print("=" * 60)

url = 'https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg'
print(f"\nDownloading image from: {url}")

img = download_image(url)
print(f"Original image size: {img.size}")

img = prepare_image(img, target_size)
print(f"Resized image to: {img.size}")

# Convert to numpy array
x = np.array(img, dtype='float32')
print(f"Array shape: {x.shape}")
print(f"Original first pixel R value (0-255): {x[0, 0, 0]}")

# Preprocessing: normalize to [-1, 1] range
# This is the standard preprocessing: (pixel_value / 127.5) - 1
x = (x / 127.5) - 1.0

first_pixel_r = x[0, 0, 0]
print(f"\n✓ ANSWER Q3: After preprocessing, first pixel R channel = {first_pixel_r:.3f}")

# ============================================
# QUESTION 4: Model output
# ============================================
print("\n" + "=" * 60)
print("QUESTION 4: Model Output")
print("=" * 60)

# Add batch dimension
X = np.expand_dims(x, axis=0)
print(f"Shape after adding batch dimension: {X.shape}")

# Transpose to NCHW format (batch, channels, height, width)
X = X.transpose(0, 3, 1, 2)
print(f"Shape after transpose to NCHW: {X.shape}")

# Run inference
print("\nRunning model inference...")
outputs = session.run([output_name], {input_name: X})
prediction = outputs[0][0][0]

print(f"\n✓ ANSWER Q4: Model output = {prediction:.2f}")

# ============================================
# SUMMARY
# ============================================
print("\n" + "=" * 60)
print("SUMMARY OF ANSWERS")
print("=" * 60)
print(f"Q1: Output name = '{output_name}'")
print(f"Q2: Target size = {target_size[0]}x{target_size[1]}")
print(f"Q3: First pixel R = {first_pixel_r:.3f}")
print(f"Q4: Model output = {prediction:.2f}")
print("=" * 60)