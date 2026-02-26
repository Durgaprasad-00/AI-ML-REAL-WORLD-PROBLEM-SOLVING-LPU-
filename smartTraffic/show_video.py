from ultralytics import YOLO
import cv2
import time

# Load YOLOv8 model
model = YOLO("yolov8m.pt")  

# Open video
cap = cv2.VideoCapture("mm.mp4.mp4")

if not cap.isOpened():
    print("Error opening video")
    exit()

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame)[0]
    car = bike = bus = truck = 0

    for box in results.boxes:
        cls = int(box.cls[0])

        if cls == 2:
            car += 1
        elif cls == 3:
            bike += 1
        elif cls == 5:
            bus += 1
        elif cls == 7:
            truck += 1

    total = car + bike + bus + truck
    if total > 30:
        density = "Heavy Traffic"
        green_time = 50
    elif total > 20:
        density = "Medium Traffic"
        green_time = 40
    elif total > 10:
        density = "Low Traffic"
        green_time = 30
    else:
        density = "Very Low Traffic"
        green_time = 20

    signal_text = f"Green Light: {green_time}s"
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    # Plot detections
    frame = results.plot()
    cv2.rectangle(frame, (10, 10), (360, 180), (0, 0, 0), -1)

    cv2.putText(frame, f"Total Vehicles: {total}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(frame, f"Cars: {car}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.putText(frame, f"Motorcycles: {bike}", (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.putText(frame, f"Trucks: {truck}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.putText(frame, f"Buses: {bus}", (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(frame,
                f"Signal: {density} | {signal_text}",
                (380, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                3)
    cv2.putText(frame, f"FPS: {int(fps)}", (20, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Smart Traffic Management (YOLOv8)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
