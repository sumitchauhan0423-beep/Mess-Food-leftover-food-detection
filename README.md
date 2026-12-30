# Mess Food Leftover Detection

A deep learning image classification project built using **Keras 3 (TensorFlow)** and **MobileNetV2** transfer learning to classify mess/canteen food leftover portions into three categories: **High**, **Medium**, and **Low**.

## Project Overview
This model is designed to help monitor and analyze food waste in college messes and canteens by automatically categorizing thali leftover images.

## Model Architecture & Training Details
* **Base Architecture:** MobileNetV2 (`alpha=0.75`, input shape: `224x224x3`)
* **Framework:** Keras 3 / TensorFlow
* **Classes (`labels.txt`):**
  * `high` – High amount of leftover food
  * `medium` – Medium amount of leftover food
  * `low` – Low amount of leftover food
* **Optimizer:** Adam (`learning_rate=1e-5`)
* **Loss Function:** Sparse Categorical Crossentropy

## Files in this Repository
* `leftover_finetuned_best_authored.keras` – Trained Keras model (architecture, configuration, and weights).
* `labels.txt` – Class labels mapped to the model's output indices.

## How to Use (Python)

```python
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the trained model
model = tf.keras.models.load_model("leftover_finetuned_best_authored.keras")

# Load class labels
with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]

# Load and preprocess a test image
img = Image.open("test_thali.jpg").resize((224, 224))
img_array = np.expand_dims(np.array(img, dtype=np.float32), axis=0)

# Make prediction
predictions = model.predict(img_array)
predicted_class = labels[np.argmax(predictions[0])]
print(f"Predicted Leftover Level: {predicted_class}")
 Author-: Sumit Chauhan (@sumitchauhan0423-beep)
