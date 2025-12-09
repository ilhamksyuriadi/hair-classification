"""
Lambda function for hair classification with correct ImageNet preprocessing
Save this as: lambda_function.py
"""

from io import BytesIO
from urllib import request
from PIL import Image
import numpy as np
import onnxruntime as ort

# Load model once when Lambda container starts
session = ort.InferenceSession('hair_classifier_empty.onnx')
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

def download_image(url):
    """Download image from URL"""
    with request.urlopen(url) as resp:
        buffer = resp.read()
    stream = BytesIO(buffer)
    img = Image.open(stream)
    return img

def prepare_image(img, target_size=(200, 200)):
    """Resize image to target size"""
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize(target_size, Image.NEAREST)
    return img

def preprocess(img):
    """Preprocess image using ImageNet normalization"""
    # Convert to numpy array
    x = np.array(img, dtype='float32')
    
    # Normalize to [0, 1]
    x = x / 255.0
    
    # ImageNet mean and std
    mean = np.array([0.485, 0.456, 0.406], dtype='float32')
    std = np.array([0.229, 0.224, 0.225], dtype='float32')
    
    # Apply ImageNet normalization
    x = (x - mean) / std
    
    # Add batch dimension
    X = np.expand_dims(x, axis=0)
    
    # Transpose to NCHW format (batch, channels, height, width)
    X = X.transpose(0, 3, 1, 2)
    
    # Ensure float32
    X = X.astype('float32')
    
    return X

def predict(url):
    """Download image, preprocess, and run prediction"""
    img = download_image(url)
    img = prepare_image(img)
    X = preprocess(img)
    
    # Run inference
    outputs = session.run([output_name], {input_name: X})
    prediction = outputs[0][0][0]
    
    return float(prediction)

def lambda_handler(event, context):
    """AWS Lambda handler function"""
    url = event['url']
    result = predict(url)
    
    return {
        'statusCode': 200,
        'body': {
            'prediction': result
        }
    }