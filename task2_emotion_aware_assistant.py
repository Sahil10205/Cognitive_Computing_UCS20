"""
UCS420 - Cognitive Computing | Lab Assignment 9
Task 2: Emotion-aware Cognitive Assistant using Facial Expression Detection
Name: Sahil Sharma | Roll No: 1024170333

Pipeline:
  Webcam frame -> face detection -> emotion classification (DeepFace, CNN trained on FER-style data)
  -> temporal smoothing -> cognitive response engine (adaptive reply / suggestion) -> overlay + optional speech

Install:
  pip install deepface opencv-python pyttsx3 tf-keras
Usage:
  python task2_emotion_aware_assistant.py            # webcam
  python task2_emotion_aware_assistant.py --image face.jpg
Press 'q' to quit.
"""
import argparse
import time
from collections import deque, Counter
import cv2
from deepface import DeepFace

# ---------- Cognitive response engine ----------
RESPONSES = {
    "happy":    "You look happy! Great time to tackle something challenging or share the good mood.",
    "sad":      "You seem a bit down. Want to take a short break, listen to music, or talk to someone?",
    "angry":    "I sense frustration. Let's take 3 deep breaths. I can pause notifications for a while.",
    "fear":     "You look anxious. Everything is okay - let's break the task into smaller steps.",
    "surprise": "Something surprising? Tell me more, I can help look into it.",
    "disgust":  "That seems unpleasant. Want me to change the topic or content?",
    "neutral":  "You seem calm and focused. Should I continue with the current task?",
}


def respond(emotion, speak_fn=None):
    msg = RESPONSES.get(emotion, "I'm here to help.")
    if speak_fn:
        speak_fn(msg)
    return msg


def make_speaker():
    try:
        import pyttsx3
        engine = pyttsx3.init()

        def _s(text):
            engine.say(text)
            engine.runAndWait()
        return _s
    except Exception:
        return None


def analyse_frame(frame):
    res = DeepFace.analyze(frame, actions=["emotion"], enforce_detection=False, silent=True)
    res = res[0] if isinstance(res, list) else res
    return res["dominant_emotion"], res["emotion"], res["region"]


def run_image(path):
    img = cv2.imread(path)
    emo, scores, region = analyse_frame(img)
    print("Detected emotion:", emo)
    for k, v in sorted(scores.items(), key=lambda x: -x[1]):
        print(f"  {k:9}: {v:.1f}%")
    print("Assistant:", respond(emo))
    x, y, w, h = region["x"], region["y"], region["w"], region["h"]
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(img, emo, (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.imwrite("emotion_output.jpg", img)
    print("Saved annotated image: emotion_output.jpg")


def run_webcam(use_speech=False):
    cap = cv2.VideoCapture(0)
    speak_fn = make_speaker() if use_speech else None
    history = deque(maxlen=10)          # temporal smoothing window
    last_emotion, last_spoken = None, 0
    message = ""
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        try:
            emo, scores, r = analyse_frame(frame)
            history.append(emo)
            smooth = Counter(history).most_common(1)[0][0]
            x, y, w, h = r["x"], r["y"], r["w"], r["h"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{smooth} ({scores[emo]:.0f}%)", (x, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            # react only when stable emotion changes (and not more than once per 8 sec)
            if smooth != last_emotion and len(history) == history.maxlen and time.time() - last_spoken > 8:
                message = respond(smooth, speak_fn)
                last_emotion, last_spoken = smooth, time.time()
        except Exception:
            pass
        cv2.putText(frame, message[:70], (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.imshow("Emotion-aware Cognitive Assistant (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--speak", action="store_true")
    a = ap.parse_args()
    run_image(a.image) if a.image else run_webcam(a.speak)
