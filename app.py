import streamlit as st
import tempfile
import cv2
from ultralytics import YOLO

st.set_page_config(layout="wide")

model = YOLO("runs/detect/train4/weights/best.pt") #load model

st.title("YOLOv8 Real-Time Class Tracking")

class_names = list(model.names.values())


#track classes and filter detections.{
selected_classes = st.multiselect(
    "Select classes to track",
    class_names,
    default=class_names
)

allowed_class_ids = {
    k for k, v in model.names.items() if v in selected_classes
}
#

uploaded_video = st.file_uploader(
    "Upload video",
    type=["mp4", "avi", "mov"]
)
#take in video from user and store it temporarily so opencv can read it frame by frame.
if uploaded_video is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read()) 

    cap = cv2.VideoCapture(tfile.name)
    frame_container = st.empty()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

#process each frame for tracking and display results
        results = model.track(
            frame,
            persist=True,
            imgsz=762,
            conf=0.5
        )

        if results[0].boxes.id is not None:
            for box, cls, track_id in zip(
                results[0].boxes.xyxy.cpu().numpy(),
                results[0].boxes.cls.cpu().numpy(),
                results[0].boxes.id.cpu().numpy()
            ):
                class_id = int(cls)

                if class_id not in allowed_class_ids:
                    continue
                    #make sure only selected classes are being tracked. i.e red car etc etc
                x1, y1, x2, y2 = map(int, box)
                label = model.names[class_id]
                #annotates boxes and labels each object with its ID.
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{label} ID:{int(track_id)}",
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_container.image(frame, use_container_width=True)
        #shows processed frames to the website UI in real time

    cap.release()
