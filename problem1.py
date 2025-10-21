import os
import cv2
import numpy as np
from ultralytics import YOLO
from yt_dlp import YoutubeDL
from deep_sort_realtime.deepsort_tracker import DeepSort

VIDEO_URL = "https://www.youtube.com/watch?v=K6xsEng2PhU"
INPUT_PATH = "input_video.mp4"
OUTPUT_PATH = "output_annotated.mp4"

#Dimensions of the ROI
ROI_FRACTIONS = [
    (0.00, 0.35),
    (1.00, 0.35),
    (1.00, 0.90),
    (0.00, 0.90),
]

#confidence threshold and iou threshold
CONF_THRESHOLD = 0.65
IOU_THRESHOLD = 0.5

#convert out the ROI fractions to pixel coordinates on the screen
def to_roi(width, height, fractions):
    return [(int(xf * width), int(yf * height)) for xf, yf in fractions]

#uses yt_dlp to download the youtube video as an mp4 and returns the outpath as the in path for process video()
def fetch_youtube_mp4(url, out_path):
    ydl_opts = {
        "format": "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/best",
        "outtmpl": out_path,
        "quiet": True,
    }
    with YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    return out_path

#
def process_video(in_path, out_path):
    #Gives it the video and uses cv2's video capture to read it
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise RuntimeError("Failed to open video")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    #Setting up the video writer so we can have an output video
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Failed to open VideoWriter")

    #set the ROI space with the ROI Fractions defined earlier created with the helper function to_roi
    roi_space = np.array(to_roi(width, height, ROI_FRACTIONS)) 
    line_x = int(width * 0.50)  # vertical tripwire at center

    # pre trained model for vehicle detection
    model = YOLO("yolov8n.pt")

    # use DEEPSORT for tracking vehicles that have been detected 
    #max age means that the tracker will keep the object for 30 frames without seeing it before deleting it
    tracker = DeepSort(max_age=30)

    #to remember which track ids have already been counted
    counted_ids = set()
    total = 0
    left_to_right = 0
    right_to_left = 0
    last_cx = {}  # track_id -> previous cx

    #loop to keep reading each frame
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO detect cars in the singular frame
        results = model.predict(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)[0]

        # Collect the vehicle detections and stores them in an array
        detections = []
        # for each of the detected boxes, check if its a car (class id 2 in COCO)
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in [2]:
                continue

            # Coordinates of the box
            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
            w = x2 - x1
            h = y2 - y1
            #YOLO's confidence in the detection
            conf = float(box.conf[0])

            # Center of the detection box as python floats
            cx = float((x1 + x2) * 0.5)
            cy = float((y1 + y2) * 0.5)

            # checks if cx and cy is within the ROI space, skip if not
            if cv2.pointPolygonTest(roi_space, (cx, cy), False) < 0:
                continue

            # Deep SORT expects [x, y, w, h]
            #append the detection to the detections array if its in the ROI
            detections.append(([x1, y1, w, h], conf, "vehicle"))

        # Update the tracker to where current detections are in that frame
        tracks = tracker.update_tracks(detections, frame=frame)

        # Draw ROI and tripwire
        #copies the frame, fills the ROI space with blue, and add that and line to the frame.
        overlay = frame.copy()
        cv2.fillPoly(overlay, [roi_space], (255, 0, 0))
        frame = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)
        cv2.line(frame, (line_x, 0), (line_x, height), (0, 0, 255), 2)

        # for each of the tracked vehicles
        for t in tracks:
            if not t.is_confirmed() or t.time_since_update > 0:
                continue

            #get the track id and bounding box of a consistent vehicle
            tid = t.track_id
            left, top, right, bottom = map(int, t.to_ltrb())
            cx = int((left + right) / 2)

            # Draw box and ID
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 200, 0), 2)
            cv2.putText(frame, f"ID {tid}", (left, max(0, top - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)

            # Crossing logic with direction
            #updates the last known cx for that track id with a new cx
            prev = last_cx.get(tid, cx)
            last_cx[tid] = cx

            #if the track id has not been counted yet, check if it has crossed the line
            if tid not in counted_ids:
                #check if the position of the previous cx was left of the line and now on the line
                #or vice versa
                crossed_lr = prev < line_x <= cx
                crossed_rl = prev > line_x >= cx
                #if crossed, add to the counted ids set and increment the counters
                if crossed_lr or crossed_rl:
                    counted_ids.add(tid)
                    total += 1
                    if crossed_lr:
                        left_to_right += 1
                    if crossed_rl:
                        right_to_left += 1

        hud = f"Cars: {total}  (L->R {left_to_right} | R->L {right_to_left})"
        cv2.putText(frame, hud, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        writer.write(frame)

    cap.release()
    writer.release()
    print(f"Total car count: {total}  (L->R {left_to_right}, R->L {right_to_left})")
    print(f"Annotated video saved to: {out_path}")

if __name__ == "__main__":
    if not os.path.exists(INPUT_PATH):
        print("Downloading video...")
        fetch_youtube_mp4(VIDEO_URL, INPUT_PATH)
    process_video(INPUT_PATH, OUTPUT_PATH)