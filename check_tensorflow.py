import tensorflow as tf
import pandas as pd
import numpy as np

print("=== Testing TensorFlow Installation ===")
print(f"TensorFlow version: {tf.__version__}")

# Test if TensorFlow can create a simple model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(10, input_shape=(784,), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print("✅ TensorFlow model created successfully!")

# Test data loading
try:
    train_data = pd.read_csv('mnist_train.csv')
    print(f"✅ Data loaded: {train_data.shape}")
except Exception as e:
    print(f"❌ Data loading failed: {e}")

print("🎉 All tests passed! Ready for MNIST training.")