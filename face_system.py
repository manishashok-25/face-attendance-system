import os
import pickle
import cv2
import numpy as np
import csv
from datetime import datetime
from collections import deque
from config import *


class FaceAttendanceSystem:
    
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_SIZE)
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        
        self.data = self._load_data()
        self._train_recognizer()
        self._init_attendance_file()
    
    def _load_data(self):
        if os.path.exists(ENCODINGS_FILE):
            with open(ENCODINGS_FILE, 'rb') as f:
                return pickle.load(f)
        return {"faces": [], "names": [], "ids": []}
    
    def _save_data(self):
        with open(ENCODINGS_FILE, 'wb') as f:
            pickle.dump(self.data, f)
    
    def _train_recognizer(self):
        if not self.data["faces"]:
            return
        faces = []
        labels = []
        for idx, face_list in enumerate(self.data["faces"]):
            for face in face_list:
                faces.append(face)
                labels.append(idx)
        if faces:
            self.recognizer.train(faces, np.array(labels))
    
    def _init_attendance_file(self):
        if not os.path.exists(ATTENDANCE_FILE):
            with open(ATTENDANCE_FILE, 'w', newline='') as f:
                csv.writer(f).writerow(["ID", "Name", "Date", "Time", "Type"])
    
    def apply_lighting_correction(self, image):
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = self.clahe.apply(l)
            return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        return self.clahe.apply(image)
    
    def detect_face(self, frame):
        corrected = self.apply_lighting_correction(frame)
        gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
        return faces, corrected, gray
    
    def extract_face(self, gray, x, y, w, h):
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (160, 160))
        face = cv2.equalizeHist(face)
        return face
    
    def register(self, name, emp_id):
        if emp_id in self.data["ids"]:
            print(f"ID {emp_id} already registered")
            return False
        
        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        
        faces_collected = []
        count = 0
        
        print("\nCapture 10 face samples. Press SPACE when face is detected.")
        
        while count < 10:
            ret, frame = cap.read()
            if not ret:
                break
            
            detected, corrected, gray = self.detect_face(frame)
            
            for (x, y, w, h) in detected:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            cv2.putText(frame, f"Samples: {count}/10 - Press SPACE", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Register Face", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') and len(detected) == 1:
                x, y, w, h = detected[0]
                face = self.extract_face(gray, x, y, w, h)
                faces_collected.append(face)
                count += 1
                print(f"Captured {count}/10")
            elif key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        if len(faces_collected) >= 5:
            self.data["faces"].append(faces_collected)
            self.data["names"].append(name)
            self.data["ids"].append(emp_id)
            self._save_data()
            self._train_recognizer()
            print(f"Registered {name} successfully")
            return True
        
        print("Registration failed - not enough samples")
        return False
    
    def liveness_check(self, cap):
        blink_count = 0
        blink_counter = 0
        start_time = datetime.now()
        
        print(f"\nBlink {REQUIRED_BLINKS} times for verification...")
        
        while blink_count < REQUIRED_BLINKS:
            elapsed = (datetime.now() - start_time).seconds
            if elapsed > LIVENESS_TIMEOUT:
                return False, []
            
            ret, frame = cap.read()
            if not ret:
                return False, []
            
            detected, _, gray = self.detect_face(frame)
            
            eyes_found = 0
            if len(detected) == 1:
                x, y, w, h = detected[0]
                roi = gray[y:y+h//2, x:x+w]
                eyes = self.eye_cascade.detectMultiScale(roi, 1.1, 5, minSize=(20, 20))
                eyes_found = len(eyes)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            if eyes_found < 2:
                blink_counter += 1
            else:
                if blink_counter >= 2:
                    blink_count += 1
                blink_counter = 0
            
            cv2.putText(frame, f"Blinks: {blink_count}/{REQUIRED_BLINKS} | Time: {LIVENESS_TIMEOUT - elapsed}s",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Liveness Check - Blink naturally", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                return False, []
        
        frames = []
        for _ in range(5):
            ret, frame = cap.read()
            if ret:
                frames.append(frame)
        
        cv2.destroyWindow("Liveness Check - Blink naturally")
        return True, frames
    
    def recognize(self, frame):
        if not self.data["faces"]:
            return None, None, 0
        
        detected, corrected, gray = self.detect_face(frame)
        
        if len(detected) != 1:
            return None, None, 0
        
        x, y, w, h = detected[0]
        face = self.extract_face(gray, x, y, w, h)
        
        label, confidence = self.recognizer.predict(face)
        
        if confidence < RECOGNITION_THRESHOLD:
            return self.data["ids"][label], self.data["names"][label], confidence
        
        return None, None, confidence
    
    def mark_attendance(self):
        if not self.data["faces"]:
            print("No registered users")
            return
        
        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        
        passed, frames = self.liveness_check(cap)
        
        if not passed:
            print("Liveness check failed")
            cap.release()
            cv2.destroyAllWindows()
            return
        
        print("Liveness verified! Recognizing...")
        
        for frame in frames:
            emp_id, name, conf = self.recognize(frame)
            if emp_id:
                now = datetime.now()
                with open(ATTENDANCE_FILE, 'a', newline='') as f:
                    csv.writer(f).writerow([
                        emp_id, name,
                        now.strftime("%Y-%m-%d"),
                        now.strftime("%H:%M:%S"),
                        "Present"
                    ])
                print(f"Attendance marked: {name} (ID: {emp_id})")
                cap.release()
                cv2.destroyAllWindows()
                return
        
        print("Face not recognized")
        cap.release()
        cv2.destroyAllWindows()
    
    def live_demo(self):
        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        
        print("\nLive Demo - Press Q to quit, A to mark attendance")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            detected, corrected, gray = self.detect_face(frame)
            
            for (x, y, w, h) in detected:
                emp_id, name, conf = None, None, 0
                if self.data["faces"]:
                    face = self.extract_face(gray, x, y, w, h)
                    label, conf = self.recognizer.predict(face)
                    if conf < RECOGNITION_THRESHOLD:
                        emp_id = self.data["ids"][label]
                        name = self.data["names"][label]
                
                color = (0, 255, 0) if name else (0, 0, 255)
                label_text = f"{name} ({100-conf:.0f}%)" if name else "Unknown"
                
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label_text, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            cv2.putText(frame, "Q=Quit | A=Attendance", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Face Recognition Demo", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('a'):
                cap.release()
                cv2.destroyAllWindows()
                self.mark_attendance()
                return
        
        cap.release()
        cv2.destroyAllWindows()


def main():
    system = FaceAttendanceSystem()
    
    while True:
        print("\n" + "=" * 40)
        print("  FACE ATTENDANCE SYSTEM")
        print("=" * 40)
        print("\n1. Register Face")
        print("2. Mark Attendance")
        print("3. Live Demo")
        print("4. View Attendance")
        print("0. Exit")
        
        choice = input("\nOption: ").strip()
        
        if choice == "1":
            name = input("Name: ").strip()
            emp_id = input("Employee ID: ").strip()
            if name and emp_id:
                system.register(name, emp_id)
        
        elif choice == "2":
            system.mark_attendance()
        
        elif choice == "3":
            system.live_demo()
        
        elif choice == "4":
            if os.path.exists(ATTENDANCE_FILE):
                with open(ATTENDANCE_FILE, 'r') as f:
                    print("\n" + f.read())
            else:
                print("No records")
        
        elif choice == "0":
            break


if __name__ == "__main__":
    main()
