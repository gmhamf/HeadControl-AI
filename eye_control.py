# =========================================
# مشروع: نظام تحكم بالرأس والعين باستخدام الكاميرا
# المطور: محمد صادق
# الانستغرام: 0_9vz
#
# -----------------------------------------
# فكرة المشروع:
# يعتمد هذا النظام على تتبع حركة الرأس والعيون باستخدام الذكاء الاصطناعي.
# تم تصميمه خصيصًا لمساعدة ذوي الهمم أو الأشخاص الذين لا يستطيعون تحريك أيديهم،
# ليتحكموا بالألعاب أو الحاسوب عن طريق حركة الرأس فقط.
#
# المميزات:
# - التحكم في الاتجاهات (يمين، يسار، أعلى، أسفل) بحركة الرأس.
# - دقة عالية في تتبع الوجه والعين بفضل Mediapipe.
# - سلاسة في الحركة عبر فلترة الاهتزاز (Smooth Motion Filtering).
# - قابل للتعديل ليعمل على أي تطبيق أو لعبة تقريبًا.
#
# يمكن تطوير الفكرة لتشمل:
#   - تحكم كامل بالفأرة.
#   - الكتابة بالنظر.
#   - تنفيذ أوامر صوتية مساعدة.
# =========================================

import cv2
import mediapipe as mp
import pyautogui
import math
import time
import numpy as np

# إعداد نموذج تتبع الوجه
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

# تشغيل الكاميرا
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

# إعدادات التحكم
sensitivity = 12
movement_threshold = 4
cooldown_time = 0.25
smooth_factor = 0.85

prev_gaze_x, prev_gaze_y = 0, 0
smoothed_x, smoothed_y = 0, 0
last_action_time = 0

def get_screen_size():
    return pyautogui.size()

def is_cooldown_passed():
    return (time.time() - last_action_time) > cooldown_time

screen_width, screen_height = get_screen_size()
print("System ready. Use head movements to control.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Frame not captured")
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        nose_tip = landmarks[1]
        nose_x, nose_y = int(nose_tip.x * w), int(nose_tip.y * h)

        if prev_gaze_x == 0 and prev_gaze_y == 0:
            smoothed_x, smoothed_y = nose_x, nose_y
        else:
            smoothed_x = int(smooth_factor * smoothed_x + (1 - smooth_factor) * nose_x)
            smoothed_y = int(smooth_factor * smoothed_y + (1 - smooth_factor) * nose_y)

        dx = smoothed_x - prev_gaze_x
        dy = smoothed_y - prev_gaze_y
        prev_gaze_x, prev_gaze_y = smoothed_x, smoothed_y

        if is_cooldown_passed():
            if dx > movement_threshold:
                pyautogui.press('right')
                last_action_time = time.time()
                print("Right")
            elif dx < -movement_threshold:
                pyautogui.press('left')
                last_action_time = time.time()
                print("Left")

            if dy > movement_threshold:
                pyautogui.press('down')
                last_action_time = time.time()
                print("Down")
            elif dy < -movement_threshold:
                pyautogui.press('up')
                last_action_time = time.time()
                print("Up")

        cv2.circle(frame, (smoothed_x, smoothed_y), 8, (0, 0, 255), -1)
        cv2.circle(frame, (smoothed_x, smoothed_y), 4, (0, 255, 0), -1)

        cv2.putText(frame, "Status: ACTIVE", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"dx: {dx}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"dy: {dy}", (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    else:
        prev_gaze_x, prev_gaze_y = 0, 0

    cv2.putText(frame, "Move head to control", (10, h - 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, "Press 'q' to quit", (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Head Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
