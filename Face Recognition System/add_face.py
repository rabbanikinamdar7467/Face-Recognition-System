import cv2
import os

name = input("Enter person name: ").strip()
save_dir = os.path.join("known_faces", name)
os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0
print("Press 'c' to capture image, 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Add Face", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        img_path = os.path.join(save_dir, f"{count}.jpg")
        cv2.imwrite(img_path, frame)
        print(f"Saved: {img_path}")
        count += 1

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
