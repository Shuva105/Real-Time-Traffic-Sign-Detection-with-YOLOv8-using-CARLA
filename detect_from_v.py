from ultralytics import YOLO
import cv2
import time  # For measuring time

# Load the trained YOLOv8 model
model = YOLO("best444.pt")  # Replace 'best.pt' with the path to your trained model
#model.to('mps')

# Path to input video
input_video_path = "new1.mp4"  # Replace with the path to your input video
output_video_path = "videoRes/test_v.mp4"  # Path to save the output video

# Open the input video
cap = cv2.VideoCapture(input_video_path)

# Get video properties
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Codec for output video

# Initialize video writer
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

# Frame counter and timer start
frame_count = 0
start_time = time.time()  # Start timing

# Process video frame by frame
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Perform object detection on the current frame
    results = model.predict(source=frame, conf=0.4, save=False, imgsz=640)  # Adjust conf and imgsz as needed

    # Annotate the frame with detection results
    annotated_frame = results[0].plot()  # YOLOv8 returns annotated frames using .plot()

    # Write the annotated frame to the output video
    out.write(annotated_frame)

    # Optional: Display the frame in a window
    cv2.imshow("YOLOv8 Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):  # Press 'q' to exit early
        break

# Timer end
end_time = time.time()
total_time = end_time - start_time  # Total processing time
processing_fps = frame_count / total_time  # FPS calculation

# Release resources
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Processing complete. Output video saved to {output_video_path}")
print(f"Total frames processed: {frame_count}")
print(f"Total processing time: {total_time:.2f} seconds")
print(f"Processing FPS: {processing_fps:.2f} frames per second")
