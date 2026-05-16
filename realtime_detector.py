import cv2
import numpy as np
import tensorflow as tf
import os

# Suppress standard TensorFlow logging to keep the terminal clean
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("Loading the Sentinel AI brain...")
model = tf.keras.models.load_model('lie_detector_model.keras')

# TensorFlow sorts folders alphabetically.
# D comes before N, N comes before T.
class_names = ['deceptive', 'neutral', 'truthful']

# Load OpenCV's pre-trained face detector
cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(cascade_path)

# Boot up the MacBook Webcam
cap = cv2.VideoCapture(0)
print("\nWebcam initialized! 🎥")
print("Look into the camera. Press 'q' on your keyboard to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from webcam.")
        break
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.1, 
        minNeighbors=5, 
        minSize=(50, 50)
    )
    
    for (x, y, w, h) in faces:
        face_roi = frame[y:y+h, x:x+w]
        resized_face = cv2.resize(face_roi, (224, 224))
        rgb_face = cv2.cvtColor(resized_face, cv2.COLOR_BGR2RGB)
        img_array = tf.expand_dims(rgb_face, 0)
        
        # Make the Prediction
        predictions = model.predict(img_array, verbose=0)
        score = predictions[0] 
        
        predicted_class = class_names[np.argmax(score)]
        confidence = 100 * np.max(score)
        
        # UI Styling (OpenCV uses BGR format: Blue, Green, Red)
        if predicted_class == 'truthful':
            box_color = (0, 255, 0) # Green
        elif predicted_class == 'deceptive':
            box_color = (0, 0, 255) # Red
        else:
            box_color = (255, 200, 0) # Blue for Neutral
            
        cv2.rectangle(frame, (x, y), (x+w, y+h), box_color, 2)
        text = f"Result: {predicted_class.capitalize()} ({confidence:.1f}%)"
        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)
        
    cv2.imshow("Sentinel AI - Live Micro-Expression Analysis", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()