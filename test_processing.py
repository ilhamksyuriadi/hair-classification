"""
Test different preprocessing methods to match the expected answers
Run it with: python test_preprocessing.py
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

# Get target size from model
input_shape = session.get_inputs()[0].shape
if input_shape[1] == 3:  # NCHW format
    target_size = (input_shape[2], input_shape[3])
else:  # NHWC format
    target_size = (input_shape[1], input_shape[2])

print(f"Target size: {target_size}")

# Download and prepare image
url = 'https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg'
img = download_image(url)
img = prepare_image(img, target_size)

# Convert to numpy array
x_original = np.array(img, dtype='float32')
print(f"\nOriginal first pixel R value (0-255): {x_original[0, 0, 0]}")

print("\n" + "="*60)
print("TESTING DIFFERENT PREPROCESSING METHODS")
print("="*60)

# Method 1: Normalize to [-1, 1] using /127.5 - 1
print("\n--- Method 1: (x / 127.5) - 1 ---")
x = (x_original / 127.5) - 1.0
print(f"First pixel R: {x[0, 0, 0]:.3f}")
X = np.expand_dims(x, axis=0).transpose(0, 3, 1, 2)
outputs = session.run([output_name], {input_name: X})
print(f"Model output: {outputs[0][0][0]:.2f}")

# Method 2: Normalize to [0, 1] using /255
print("\n--- Method 2: x / 255 ---")
x = x_original / 255.0
print(f"First pixel R: {x[0, 0, 0]:.3f}")
X = np.expand_dims(x, axis=0).transpose(0, 3, 1, 2)
outputs = session.run([output_name], {input_name: X})
print(f"Model output: {outputs[0][0][0]:.2f}")

# Method 3: No normalization (use raw values)
print("\n--- Method 3: No normalization (raw 0-255) ---")
x = x_original.copy()
print(f"First pixel R: {x[0, 0, 0]:.3f}")
X = np.expand_dims(x, axis=0).transpose(0, 3, 1, 2)
outputs = session.run([output_name], {input_name: X})
print(f"Model output: {outputs[0][0][0]:.2f}")

# Method 4: Divide by 10 (sometimes used)
print("\n--- Method 4: x / 10 ---")
x = x_original / 10.0
print(f"First pixel R: {x[0, 0, 0]:.3f}")
X = np.expand_dims(x, axis=0).transpose(0, 3, 1, 2)
outputs = session.run([output_name], {input_name: X})
print(f"Model output: {outputs[0][0][0]:.2f}")

# Method 5: ImageNet normalization (mean subtraction and std division)
print("\n--- Method 5: ImageNet normalization ---")
x = x_original / 255.0
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])
x = (x - mean) / std
print(f"First pixel R: {x[0, 0, 0]:.3f}")
X = np.expand_dims(x, axis=0).transpose(0, 3, 1, 2)
outputs = session.run([output_name], {input_name: X})
print(f"Model output: {outputs[0][0][0]:.2f}")

print("\n" + "="*60)
print("COMPARE YOUR RESULTS ABOVE TO THE EXPECTED OPTIONS:")
print("="*60)
print("Q3 options: -10.73, -1.073, 1.073, 10.73")
print("Q4 options: 0.09, 0.49, 0.69, 0.89")
print("\nFind which method gives values closest to these options!")