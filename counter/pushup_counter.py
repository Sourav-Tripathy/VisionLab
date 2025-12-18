import cv2
import mediapipe as mp
import numpy as np

from utils import calculate_angle 

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

count = 0
stage = "UP" 


DOWN_ANGLE_THRESHOLD = 90  
UP_ANGLE_THRESHOLD = 140    # Angle above which the arm is considered "up"

def run_pushup_counter():
    global count, stage

    cap = cv2.VideoCapture(0) 

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Ignoring empty camera frame.")
                break
                
            # 1. Process Image
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            # Get image dimensions for drawing text
            height, width, _ = image.shape

            try:
                landmarks = results.pose_landmarks.landmark
                
                shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                            landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
                elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                         landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
                wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                         landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
                
                angle = calculate_angle(shoulder, elbow, wrist)
                
                if angle > UP_ANGLE_THRESHOLD:
                    stage = "UP"
                if angle < DOWN_ANGLE_THRESHOLD and stage == 'UP':
                    stage = "DOWN"
                    count += 1
                
                elbow_pixel_coords = tuple(np.multiply(elbow, [width, height]).astype(int))

                cv2.putText(image, str(int(angle)), 
                            elbow_pixel_coords, 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
                           
            except Exception as e:
                pass

            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                    mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2), 
                                    mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2))
            
            cv2.putText(image, 'REPS: ' + str(count), (10,30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(image, 'STAGE: ' + stage, (10,70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

            cv2.imshow('MediaPipe Pushup Counter', image)

            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_pushup_counter()