import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
import os

print("=== MNIST Digit Recognition ===")

# 1. Load and verify data
print("1. Loading data...")
train_data = pd.read_csv('mnist_train.csv')
test_data = pd.read_csv('mnist_test.csv')


print(f"   Train data: {train_data.shape}")
print(f"   Test data: {test_data.shape}")

# 2. Prepare the data
print("2. Preparing data...")

# Separate features (pixels) and labels
X_train = train_data.iloc[:, 1:].values  # All columns except first
y_train = train_data.iloc[:, 0].values   # First column (labels)
X_test = test_data.iloc[:, 1:].values
y_test = test_data.iloc[:, 0].values

print(f"   X_train shape: {X_train.shape}")
print(f"   y_train shape: {y_train.shape}")

# Normalize pixel values from 0-255 to 0-1
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# Reshape for CNN (images are 28x28 pixels)
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

print(f"   Reshaped X_train: {X_train.shape}")

# Convert labels to categorical (one-hot encoding)
y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)

# 3. Visualize some samples
print("3. Visualizing samples...")
plt.figure(figsize=(12, 6))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X_train[i].reshape(28, 28), cmap='gray')
    plt.title(f"Label: {np.argmax(y_train[i])}")
    plt.axis('off')
plt.tight_layout()
plt.savefig('sample_digits.png')
plt.show()

# 4. Build the CNN model
print("4. Building CNN model...")

model = keras.Sequential([
    # First convolutional layer
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    
    # Second convolutional layer  
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Third convolutional layer
    layers.Conv2D(64, (3, 3), activation='relu'),
    
    # Dense layers
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),  # Prevent overfitting
    layers.Dense(10, activation='softmax')  # Output layer for 10 digits (0-9)
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("   Model architecture:")
model.summary()

# 5. Train the model
print("5. Training model...")
print("   This may take a few minutes...")

history = model.fit(
    X_train, y_train,
    batch_size=128,
    epochs=10,
    validation_data=(X_test, y_test),
    verbose=1
)

# 6. Evaluate the model
print("6. Evaluating model...")
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"   Final Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"   Test Loss: {test_loss:.4f}")

# 7. Save the model
print("7. Saving model...")
model.save('mnist_model.h5')
print("   Model saved as 'mnist_model.h5'")

# 8. Plot training history
print("8. Generating training plots...")
plt.figure(figsize=(15, 5))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history.png')
plt.show()

# 9. Make some predictions
print("9. Making predictions...")
predictions = model.predict(X_test[:10])
predicted_labels = np.argmax(predictions, axis=1)
true_labels = np.argmax(y_test[:10], axis=1)

print("   Sample predictions:")
for i in range(10):
    status = "✓" if predicted_labels[i] == true_labels[i] else "✗"
    print(f"   True: {true_labels[i]}, Predicted: {predicted_labels[i]} {status}")

print("\n🎉 Training completed successfully!")
print(f"📊 Final accuracy: {test_accuracy*100:.2f}%")
print("💾 Model saved as 'mnist_model.h5'")
print("📈 Charts saved as 'sample_digits.png' and 'training_history.png'")