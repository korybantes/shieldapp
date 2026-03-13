import opennsfw2 as n2
import tf2onnx
import tensorflow as tf
import os
import sys

try:
    print("Loading opennsfw2 model...")
    model = n2.make_open_nsfw_model()

    print("Converting to ONNX...")
    # The input shape for opennsfw2 is (None, 224, 224, 3)
    spec = (tf.TensorSpec((None, 224, 224, 3), tf.float32, name="input_1"),)
    output_path = r"c:\Users\Admin\Desktop\ekrankoruyucu\shield-app\modules\shield-engine\android\src\main\assets\opennsfw2.onnx"
    
    # Create directory if not exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    tf2onnx.convert.from_keras(model, input_signature=spec, opset=13, output_path=output_path)

    print(f"Successfully saved ONNX model to {output_path}")

except Exception as e:
    print(f"Error during conversion: {e}")
    sys.exit(1)
