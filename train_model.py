import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os

# 1. Setup Data Loaders (Splitting into Training and Testing sets)
# This automatically reads the folder structure we made in Step 2!
print("Loading datasets...")
dataset_dir = "dataset"
batch_size = 16 # How many images it looks at before updating its knowledge
img_height = 224
img_width = 224

# The Training Set (80% of data)
train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

# The Testing/Validation Set (20% of data)
val_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

# Identify the categories (Should be 'deceptive' and 'truthful')
class_names = train_ds.class_names
print(f"Detected classes: {class_names}")

# 2. Build the Convolutional Neural Network (CNN) Architecture
print("Building the CNN Architecture...")
model = models.Sequential([
    # Input Layer & Normalization (Converts pixel values from 0-255 to 0-1)
    layers.Rescaling(1./255, input_shape=(img_height, img_width, 3)),
    
    # First Convolutional Block (Feature Extraction + Pooling)
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    
    # Second Convolutional Block
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    
    # Third Convolutional Block
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    
    # Fully Connected Layers (Making the final decision)
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    
    # Output Layer (Softmax for classification into 2 categories)
    layers.Dense(len(class_names), activation='softmax')
])

# 3. Compile the Model
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
)

# View the architecture summary
model.summary()

# 4. Train the Model!
print("\nStarting Training Phase...")
epochs = 10 # Number of times the model will look at the entire dataset
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)

# 5. Save the trained brain to a file so we can use it in the real-time webcam step
model.save('lie_detector_model.keras')
print("\nModel saved successfully as 'lie_detector_model.keras'!")
