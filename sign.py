import cv2
import numpy as np
import math
from cvzone.HandTrackingModule import HandDetector
from tensorflow.keras.models import load_model
import pyttsx3
import time

# Load the trained model
model = load_model('sign_to_speech_model.h5')

# List of gestures (update with your folder names)
class_names = ['Hello', 'Yes', 'No','Bye']  

# Initialize hand detector and text-to-speech
detector = HandDetector(maxHands=1)
engine = pyttsx3.init()
engine.setProperty('rate', 150)   # speed of speech
engine.setProperty('volume', 1.0) # volume

# Webcam setup
cap = cv2.VideoCapture(0)
offset = 20
imgSize = 300

# To prevent repeated speaking of same word
last_gesture = ""
last_spoken_time = 0
cooldown_time = 2  # seconds between repeated speeches

while True:
    success, img = cap.read()
    hands, img = detector.findHands(img)
    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
        imgCrop = img[y - offset:y + h + offset, x - offset:x + w + offset]

        if imgCrop.size != 0:
            aspectRatio = h / w
            if aspectRatio > 1:
                k = imgSize / h
                wCal = math.ceil(k * w)
                imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                wGap = math.ceil((imgSize - wCal) / 2)
                imgWhite[:, wGap:wCal + wGap] = imgResize
            else:
                k = imgSize / w
                hCal = math.ceil(k * h)
                imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                hGap = math.ceil((imgSize - hCal) / 2)
                imgWhite[hGap:hCal + hGap, :] = imgResize

            # Preprocess image for model
            img_input = np.expand_dims(imgWhite / 255.0, axis=0)
            prediction = model.predict(img_input)
            index = np.argmax(prediction)
            gesture = class_names[index]

            # Display recognized text
            cv2.putText(img, f"Detected: {gesture}", (x, y - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
            
            # Speak only if gesture changes or after cooldown
            current_time = time.time()
            if gesture != last_gesture or (current_time - last_spoken_time) > cooldown_time:
                print(f"🖐️ Gesture: {gesture}")
                engine.say(gesture)
                engine.runAndWait()
                last_gesture = gesture
                last_spoken_time = current_time

    # Add on-screen text output box
    cv2.rectangle(img, (20, 400), (620, 460), (0, 0, 0), -1)
    cv2.putText(img, f"Text Output: {last_gesture}", (30, 440),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Sign to Speech Translator", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
