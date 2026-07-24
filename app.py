import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

try:
    import sounddevice as sd
except Exception:  # pragma: no cover
    sd = None

try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover
    YOLO = None

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
except Exception:  # pragma: no cover
    mp = None
    vision = None
    BaseOptions = None


st.set_page_config(page_title="AI Interview Proctor", layout="wide")


MODEL_PATH = Path(r"C:\Users\Yamraj\Desktop\steam\face_landmarker.task")


def init_state():
    if "risk" not in st.session_state:
        st.session_state.risk = 0
    if "events" not in st.session_state:
        st.session_state.events = []
    if "eye_status" not in st.session_state:
        st.session_state.eye_status = "CENTER"
    if "head_status" not in st.session_state:
        st.session_state.head_status = "CENTER"
    if "face_count" not in st.session_state:
        st.session_state.face_count = 0
    if "audio_status" not in st.session_state:
        st.session_state.audio_status = "SILENT"
    if "volume" not in st.session_state:
        st.session_state.volume = 0.0
    if "phone_detected" not in st.session_state:
        st.session_state.phone_detected = False
    if "status_text" not in st.session_state:
        st.session_state.status_text = "Starting up..."
    if "error" not in st.session_state:
        st.session_state.error = None


def add_event(message: str) -> None:
    st.session_state.events.append(f"{time.strftime('%H:%M:%S')} {message}")
    st.session_state.events = st.session_state.events[-10:]


def run_proctoring():
    init_state()

    missing_deps = []
    if YOLO is None:
        missing_deps.append("ultralytics")
    if mp is None or vision is None or BaseOptions is None:
        missing_deps.append("mediapipe")

    if missing_deps:
        st.warning(
            f"Running with limited features. Missing: {', '.join(missing_deps)}")

    model = YOLO("yolov8n.pt") if YOLO is not None else None

    detector = None
    if model is not None and mp is not None and vision is not None and BaseOptions is not None and MODEL_PATH.exists():
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        detector = vision.FaceLandmarker.create_from_options(options)
        add_event("MediaPipe face model loaded")
    else:
        add_event("Face model unavailable; using OpenCV fallback")

    face_cascade = None
    try:
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    except Exception:
        face_cascade = None

    if "camera" not in st.session_state:
        st.session_state.camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    cap = st.session_state.camera
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        st.session_state.error = "Unable to open the webcam. Check camera permissions."
        st.error(st.session_state.error)
        st.stop()

    LEFT_EYE = [33, 7, 163, 144, 145, 153, 154,
                155, 133, 173, 157, 158, 159, 160, 161, 246]
    RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390,
                 249, 263, 466, 388, 387, 386, 385, 384, 398]
    LEFT_IRIS = [468, 469, 470, 471, 472]
    RIGHT_IRIS = [473, 474, 475, 476, 477]
    NOSE = 1
    FOREHEAD = 10
    CHIN = 152
    LEFT_CHEEK = 234
    RIGHT_CHEEK = 454
    HEAD_POINTS = [NOSE, FOREHEAD, CHIN, LEFT_CHEEK, RIGHT_CHEEK]

    LOOK_AWAY_THRESHOLD = 2.0
    FACE_MISSING_THRESHOLD = 2.0
    MULTIPLE_FACE_TIME = 2.0
    SAMPLE_RATE = 16000
    SPEECH_THRESHOLD = 0.015
    SILENCE_THRESHOLD = 0.005
    UNEXPECTED_AUDIO_THRESHOLD = 0.04

    look_away_start = None
    multiple_face_start = None
    missing_start = None
    cheating_reported = False
    multiple_face_reported = False
    missing_reported = False
    phone_reported = False
    multiple_person_reported = False
    unexpected_audio_reported = False
    look_away_reported = False
    head_turn_reported = False
    blur_reported = False
    risk = 0
    question_time = None
    voice_state = {
        "volume": 0.0,
        "speaking": False,
        "unexpected_audio": False,
        "multiple_voices": False,
        "answer_time": None,
        "answer_delay": None,
    }

    def audio_callback(indata, frames, time_info, status):
        nonlocal risk, question_time
        if status:
            print(status)

        volume = np.sqrt(np.mean(indata.astype(np.float32) ** 2))
        voice_state["volume"] = volume

        if volume > SPEECH_THRESHOLD:
            if not voice_state["speaking"]:
                voice_state["speaking"] = True
                voice_state["multiple_voices"] = False
                voice_state["unexpected_audio"] = False
                voice_state["answer_time"] = time.time()
                if question_time is not None and voice_state["answer_delay"] is None:
                    voice_state["answer_delay"] = voice_state["answer_time"] - \
                        question_time
                    print(f"Delay = {voice_state['answer_delay']:.1f} seconds")
        elif volume < SILENCE_THRESHOLD:
            if voice_state["speaking"]:
                voice_state["speaking"] = False

        if volume > UNEXPECTED_AUDIO_THRESHOLD:
            voice_state["unexpected_audio"] = True
        else:
            voice_state["unexpected_audio"] = False

    frame_counter = 0
    cached_results = []
    cached_face_result = None
    last_ui_update = time.time()
    prev_time = time.time()

    st.title("AI Interview Proctor")
    st.caption("Live webcam monitoring for attention, audio, and presence")
    if missing_deps:
        st.info(
            f"Running with limited features. Missing: {', '.join(missing_deps)}")

    selected_device = None
    if sd is not None:
        devices = sd.query_devices()
        input_devices = [
            d for d in devices if d["max_input_channels"] > 0
        ]
        device_names = [d["name"] for d in input_devices]
        if device_names:
            default_idx = sd.default.device[0]
            default_name = devices[default_idx]["name"] if default_idx is not None else device_names[0]
            selected_name = st.sidebar.selectbox(
                "Microphone",
                device_names,
                index=device_names.index(
                    default_name) if default_name in device_names else 0
            )
            selected_device = next(
                (i for i, d in enumerate(input_devices)
                 if d["name"] == selected_name),
                0
            )
        else:
            st.sidebar.warning("No input devices found")

    if sd is not None and selected_device is not None:
        device_id = selected_device
        stream = sd.InputStream(
            device=device_id,
            callback=lambda indata, frames, t, status: audio_callback(
                indata, frames, t, status),
            channels=1,
            samplerate=SAMPLE_RATE,
        )
        stream.start()
    elif sd is not None:
        device_id = sd.default.device[0]
        stream = sd.InputStream(
            device=device_id,
            callback=lambda indata, frames, t, status: audio_callback(
                indata, frames, t, status),
            channels=1,
            samplerate=SAMPLE_RATE,
        )
        stream.start()

    frame_placeholder = st.empty()
    metric_container = st.container()
    with metric_container:
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        risk_placeholder = c1.empty()
        eye_placeholder = c2.empty()
        head_placeholder = c3.empty()
        audio_placeholder = c4.empty()
        face_placeholder = c5.empty()
        phone_placeholder = c6.empty()

    progress_placeholder = st.empty()
    timeline_placeholder = st.empty()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.session_state.error = "Camera frame capture failed."
            st.error(st.session_state.error)
            break

        frame = cv2.flip(frame, 1)
        frame_counter += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        cv2.putText(
            frame,
            f"Blur:{blur_score:.0f}",
            (20, 440),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )
        if blur_score < 80:
            if not blur_reported:
                add_event("Camera Blur")
                blur_reported = True
            risk = min(risk + 5, 100)
        else:
            blur_reported = False

        person_count = 0
        phone_detected = False

        if model is not None and frame_counter % 5 == 0:
            cached_results = model(frame, verbose=False)
        results = cached_results
        for result_obj in results:
            for box in result_obj.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                conf = float(box.conf[0])
                if conf < 0.50:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                if label == "cell phone":
                    phone_detected = True
                elif label == "person":
                    person_count += 1

        if person_count > 1:
            if not multiple_person_reported:
                add_event("Multiple people detected")
                risk += 50
                multiple_person_reported = True
        else:
            multiple_person_reported = False

        if phone_detected:
            if not phone_reported:
                add_event("Phone detected")
                risk += 40
                phone_reported = True
        else:
            phone_reported = False

        if voice_state["unexpected_audio"]:
            if not unexpected_audio_reported:
                add_event("Unexpected audio detected")
                risk += 20
                unexpected_audio_reported = True
        else:
            unexpected_audio_reported = False

        if voice_state["answer_delay"] is not None and voice_state["answer_delay"] > 5.0:
            if not voice_state.get("delay_reported", False):
                add_event("Long answer delay detected")
                risk += 10
                voice_state["delay_reported"] = True

        h, w, _ = frame.shape
        status = "NO FACE"
        face_count = 0
        if detector is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp = int(time.time() * 1000)
            if frame_counter % 2 == 0:
                cached_face_result = detector.detect_for_video(
                    mp_image, timestamp)
            result = cached_face_result
            if result is not None and result.face_landmarks:
                face_count = len(result.face_landmarks)
                face = result.face_landmarks[0]

                cv2.putText(frame, f"Faces : {face_count}", (30, 280),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

                current_time = time.time()
                if face_count > 1:
                    if multiple_face_start is None:
                        multiple_face_start = current_time
                        multiple_face_reported = False
                    elapsed_face = current_time - multiple_face_start
                    if elapsed_face > MULTIPLE_FACE_TIME and not multiple_face_reported:
                        add_event("Multiple faces detected")
                        multiple_face_reported = True
                        risk += 30
                else:
                    multiple_face_start = None
                    multiple_face_reported = False

                for idx in LEFT_EYE + RIGHT_EYE:
                    p = face[idx]
                    x = int(p.x * w)
                    y = int(p.y * h)
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

                left_iris = []
                for idx in LEFT_IRIS:
                    p = face[idx]
                    x = int(p.x * w)
                    y = int(p.y * h)
                    left_iris.append((x, y))
                    cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)

                right_iris = []
                for idx in RIGHT_IRIS:
                    p = face[idx]
                    x = int(p.x * w)
                    y = int(p.y * h)
                    right_iris.append((x, y))
                    cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)

                for idx in HEAD_POINTS:
                    p = face[idx]
                    x = int(p.x * w)
                    y = int(p.y * h)
                    cv2.circle(frame, (x, y), 5, (255, 255, 0), -1)

                if len(left_iris) and len(right_iris):
                    left_iris = np.array(left_iris, dtype=np.float32)
                    right_iris = np.array(right_iris, dtype=np.float32)
                    (left_cx, left_cy), _ = cv2.minEnclosingCircle(left_iris)
                    (right_cx, right_cy), _ = cv2.minEnclosingCircle(right_iris)
                    cv2.circle(frame, (int(left_cx), int(left_cy)),
                               3, (255, 0, 0), -1)
                    cv2.circle(frame, (int(right_cx), int(right_cy)),
                               3, (255, 0, 0), -1)

                    left_corner = face[33]
                    right_corner = face[133]
                    lx = int(left_corner.x * w)
                    rx = int(right_corner.x * w)
                    denominator = rx - lx or 1
                    eye_ratio = (left_cx - lx) / denominator

                    if eye_ratio < 0.35:
                        eye_status = "LEFT"
                    elif eye_ratio > 0.65:
                        eye_status = "RIGHT"
                    else:
                        eye_status = "CENTER"

                    nose = face[NOSE]
                    left = face[LEFT_CHEEK]
                    right = face[RIGHT_CHEEK]
                    center = (left.x + right.x) / 2
                    difference = nose.x - center

                    head_status = "CENTER"
                    if difference > 0.03:
                        head_status = "RIGHT"
                    elif difference < -0.03:
                        head_status = "LEFT"

                    status = f"EYE: {eye_status} | HEAD: {head_status}"
                    attention = "ATTENTIVE" if head_status == "CENTER" and eye_status == "CENTER" else "LOOKING AWAY"

                    if head_status != "CENTER":
                        if not head_turn_reported:
                            add_event("Head turn detected")
                            risk += 15
                            head_turn_reported = True
                    else:
                        head_turn_reported = False

                    pitch = nose.y - ((face[FOREHEAD].y + face[CHIN].y) / 2)
                    if pitch > 0.02:
                        cv2.putText(frame, "LOOKING DOWN", (30, 210),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                    elif pitch < -0.02:
                        cv2.putText(frame, "LOOKING UP", (30, 210),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                else:
                    status = "NO FACE"
                    attention = "LOOKING AWAY"
            else:
                status = "NO FACE"
                attention = "LOOKING AWAY"
                current_time = time.time()
                if missing_start is None:
                    missing_start = current_time
                    missing_reported = False
                elapsed_missing = current_time - missing_start
                if elapsed_missing > FACE_MISSING_THRESHOLD and not missing_reported:
                    add_event("Candidate left camera")
                    risk += 40
                    missing_reported = True
                look_away_start = None
        else:
            status = "NO FACE"
            attention = "LOOKING AWAY"
            current_time = time.time()
            if missing_start is None:
                missing_start = current_time
                missing_reported = False
            elapsed_missing = current_time - missing_start
            if elapsed_missing > FACE_MISSING_THRESHOLD and not missing_reported:
                add_event("Candidate left camera")
                risk += 40
                missing_reported = True
            look_away_start = None

        cv2.putText(frame, status, (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        if attention == "LOOKING AWAY":
            if not look_away_reported:
                add_event("Looking away")
                risk += 10
                look_away_reported = True
            if look_away_start is None:
                look_away_start = time.time()
                cheating_reported = False
            elapsed = time.time() - look_away_start
            cv2.putText(frame, f"Looking Away: {elapsed:.1f}s", (
                30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(frame, attention, (30, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            look_away_start = None
            cheating_reported = False
            look_away_reported = False
            cv2.putText(frame, attention, (30, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        audio_status = "SPEAKING" if voice_state["speaking"] else "SILENT"
        cv2.putText(frame, f"Audio: {audio_status}", (30, 380),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(frame, f"Volume: {voice_state['volume']:.1f}", (
            30, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        risk = min(100, risk)
        color = (0, 255, 0)
        if risk > 30:
            color = (0, 255, 255)
        if risk > 60:
            color = (0, 0, 255)

        cv2.putText(frame, f"Risk : {risk}", (20, 350),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
        if risk > 60:
            cv2.putText(frame, "CHEATING", (250, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        st.session_state.risk = risk
        st.session_state.eye_status = eye_status if "eye_status" in locals() else "CENTER"
        st.session_state.head_status = head_status if "head_status" in locals() else "CENTER"
        st.session_state.face_count = face_count
        st.session_state.audio_status = audio_status
        st.session_state.volume = voice_state["volume"]
        st.session_state.phone_detected = phone_detected
        st.session_state.status_text = status

        frame_placeholder.image(frame, channels="BGR")

        if time.time() - last_ui_update > 0.5:
            risk_placeholder.metric("Risk Score", st.session_state.risk)
            eye_placeholder.metric("Eye", st.session_state.eye_status)
            head_placeholder.metric("Head", st.session_state.head_status)
            audio_placeholder.metric("Audio", st.session_state.audio_status)
            face_placeholder.metric("Faces", st.session_state.face_count)
            phone_placeholder.metric(
                "Phone", "Yes" if st.session_state.phone_detected else "No")
            progress_placeholder.progress(
                min(st.session_state.risk / 100, 1.0))
            timeline_placeholder.code("\n".join(
                st.session_state.events[-8:]) if st.session_state.events else "No events yet")
            last_ui_update = time.time()

        current = time.time()
        fps = 1 / (current - prev_time)
        prev_time = current
        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

    if sd is not None:
        stream.stop()
        stream.close()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_proctoring()
