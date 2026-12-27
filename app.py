
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
from collections import Counter
import time
import cv2
import tempfile
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bottled Water Inspection",
    page_icon="💧",
    layout="wide"
)

MODEL_PATH = Path("models/best.pt")
CONFIDENCE = 0.25


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


model = load_model()


# ==========================================
# 3. DASHBOARD HEADER
# ==========================================

st.title("Bottled Water Packaging Inspection")

st.write(
    "Deep Learning-Based Object Detection "
    "Using YOLO11n"
)

st.caption(
    "Automated detection and tracking of "
    "Bottle, Cap, and Label components."
)

st.divider()


# ==========================================
# 4. INSPECTION MODE
# ==========================================

mode = st.radio(
    "Select Inspection Mode",
    ["Image Inspection", "Video Inspection"],
    horizontal=True
)


# ==========================================
# 5. IMAGE INSPECTION
# ==========================================

if mode == "Image Inspection":

    uploaded_file = st.file_uploader(
        "Upload a conveyor belt image",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            if st.button(
                "Run Image Inspection",
                type="primary"
            ):

                start_time = time.perf_counter()

                results = model.predict(
                    source=image,
                    conf=CONFIDENCE,
                    verbose=False
                )

                inference_time = (
                    time.perf_counter() - start_time
                ) * 1000

                result = results[0]
                annotated_image = result.plot()

                counts = Counter()

                if result.boxes is not None:

                    for class_id in result.boxes.cls.tolist():

                        class_name = model.names[int(class_id)]
                        counts[class_name] += 1

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("Original Image")
                    st.image(image, width="stretch")

                with col2:
                    st.subheader("Detection Results")
                    st.image(
                        annotated_image[:, :, ::-1],
                        width="stretch"
                    )

                st.divider()
                st.subheader("Inspection Summary")

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Bottles", counts["Bottle"])
                c2.metric("Caps", counts["Cap"])
                c3.metric("Labels", counts["Label"])

                c4.metric(
                    "Inference Time",
                    f"{inference_time:.2f} ms"
                )

                st.success("Image inspection completed.")

        except Exception as e:
            st.error(f"Image inspection failed: {e}")


# ==========================================
# 6. VIDEO INSPECTION WITH BYTETRACK
# ==========================================

elif mode == "Video Inspection":

    uploaded_video = st.file_uploader(
        "Upload a conveyor belt video",
        type=["mp4", "avi", "mov"],
        key="video_upload"
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button(
            "Run Video Inspection",
            type="primary"
        ):

            input_path = None
            output_path = None
            cap = None
            writer = None

            try:

                # ----------------------------------
                # Save uploaded video temporarily
                # ----------------------------------

                video_suffix = Path(
                    uploaded_video.name
                ).suffix.lower()

                if video_suffix not in [".mp4", ".avi", ".mov"]:
                    video_suffix = ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=video_suffix
                ) as temp_input:

                    temp_input.write(
                        uploaded_video.getbuffer()
                    )

                    input_path = temp_input.name

                # ----------------------------------
                # Open video
                # ----------------------------------

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    raise RuntimeError(
                        "Unable to open the uploaded video."
                    )

                fps = cap.get(cv2.CAP_PROP_FPS)

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                width = int(
                    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                )

                height = int(
                    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                )

                if fps <= 0:
                    fps = 25.0

                if total_frames <= 0:
                    raise RuntimeError(
                        "The video contains no readable frames."
                    )

                # ----------------------------------
                # Create output video
                # ----------------------------------

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_output:

                    output_path = temp_output.name

                fourcc = cv2.VideoWriter_fourcc(
                    *"mp4v"
                )

                writer = cv2.VideoWriter(
                    output_path,
                    fourcc,
                    fps,
                    (width, height)
                )

                if not writer.isOpened():
                    raise RuntimeError(
                        "Unable to create the output video."
                    )

                # ----------------------------------
                # Reset previous tracker state
                # ----------------------------------

                if (
                    getattr(model, "predictor", None)
                    is not None
                    and getattr(
                        model.predictor,
                        "trackers",
                        None
                    )
                ):

                    for tracker in model.predictor.trackers:
                        tracker.reset()

                # ----------------------------------
                # Initialize counters
                # ----------------------------------

                total_counts = Counter()

                unique_bottles = set()

                frame_count = 0

                total_inference_time = 0.0

                progress_bar = st.progress(0)

                status_text = st.empty()

                # ----------------------------------
                # Process video frame by frame
                # ----------------------------------

                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    start_time = time.perf_counter()

                    # YOLO11n + ByteTrack
                    results = model.track(
                        source=frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        conf=CONFIDENCE,
                        verbose=False
                    )

                    frame_inference_time = (
                        time.perf_counter() - start_time
                    ) * 1000

                    total_inference_time += (
                        frame_inference_time
                    )

                    result = results[0]

                    # ----------------------------------
                    # Count detections and unique bottles
                    # ----------------------------------

                    if result.boxes is not None:

                        for box in result.boxes:

                            class_id = int(box.cls[0])

                            class_name = model.names[
                                class_id
                            ]

                            # Total detections per frame
                            total_counts[class_name] += 1

                            # Unique tracked bottle IDs
                            if (
                                class_name == "Bottle"
                                and box.id is not None
                            ):

                                track_id = int(
                                    box.id[0]
                                )

                                unique_bottles.add(
                                    track_id
                                )

                    # ----------------------------------
                    # Draw tracking results
                    # ----------------------------------

                    annotated_frame = result.plot()

                    writer.write(annotated_frame)

                    frame_count += 1

                    progress = min(
                        frame_count / total_frames,
                        1.0
                    )

                    progress_bar.progress(progress)

                    status_text.text(
                        f"Processing frame "
                        f"{frame_count} of {total_frames}"
                    )

                # ----------------------------------
                # Release video resources
                # ----------------------------------

                cap.release()
                cap = None

                writer.release()
                writer = None

                if frame_count == 0:
                    raise RuntimeError(
                        "No video frames were processed."
                    )

                # ----------------------------------
                # Calculate performance
                # ----------------------------------

                average_inference = (
                    total_inference_time / frame_count
                )

                processing_fps = (
                    1000 / average_inference
                    if average_inference > 0
                    else 0
                )

                # ----------------------------------
                # Display processed video
                # ----------------------------------

                st.success(
                    "Video inspection completed."
                )

                status_text.text(
                    f"Completed: {frame_count} frames processed."
                )

                st.subheader("Processed Video")

                st.video(output_path)

                with open(output_path, "rb") as video_file:

                    st.download_button(
                        "Download Inspected Video",
                        data=video_file,
                        file_name="inspected_video.mp4",
                        mime="video/mp4"
                    )

                st.divider()

                # ----------------------------------
                # Video Inspection Summary
                # ----------------------------------

                st.subheader(
                    "Video Inspection Summary"
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Unique Bottles",
                    len(unique_bottles)
                )

                c2.metric(
                    "Bottle Detections",
                    total_counts["Bottle"]
                )

                c3.metric(
                    "Cap Detections",
                    total_counts["Cap"]
                )

                c4.metric(
                    "Label Detections",
                    total_counts["Label"]
                )

                st.divider()

                # ----------------------------------
                # Processing Performance
                # ----------------------------------

                st.subheader(
                    "Processing Performance"
                )

                p1, p2, p3, p4 = st.columns(4)

                p1.metric(
                    "Processed Frames",
                    frame_count
                )

                p2.metric(
                    "Average Inference Time",
                    f"{average_inference:.2f} ms"
                )

                p3.metric(
                    "Inference FPS",
                    f"{processing_fps:.2f}"
                )

                p4.metric(
                    "Video FPS",
                    f"{fps:.2f}"
                )

                st.info(
                    "Unique Bottles represents the number of "
                    "different Bottle tracking IDs observed. "
                    "Tracking IDs may change if an object is "
                    "lost and detected again."
                )

                st.caption(
                    "Bottle, Cap, and Label Detections are "
                    "total detections across all processed frames, "
                    "not unique physical objects."
                )

            except Exception as e:

                st.error(
                    f"Video processing failed: {e}"
                )

            finally:

                if cap is not None:
                    cap.release()

                if writer is not None:
                    writer.release()

                if (
                    input_path
                    and os.path.exists(input_path)
                ):
                    os.remove(input_path)

                if (
                    output_path
                    and os.path.exists(output_path)
                ):
                    # Keep output while Streamlit is displaying
                    # and offering it for download.
                    pass
