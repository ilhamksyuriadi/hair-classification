FROM agrigorev/model-2025-hairstyle:v1

RUN pip install pillow onnxruntime numpy

COPY lambda_function.py .

CMD ["lambda_function.lambda_handler"]