import os
import csv
import cv2
import mediapipe as mp

ALL_DATASET_PATHS = [
    "dataset/", 
    "DATASET-2/", 
    "dataset-3/", 
    "YogaPoses/", 
    "archive/", 
    "archive-2/", 
    "archive-3/"
] 
OUTPUT_CSV_FILE = "yoga_pose_landmarks.csv"

mp_pose = mp.solutions.pose
pose_detector = mp_pose.Pose(static_image_mode=True, model_complexity=2)

header = ["pose_name"]
for i in range(33):
    header += [f'x{i}', f'y{i}', f'z{i}', f'v{i}']

with open(OUTPUT_CSV_FILE, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(header)

    for dataset_path in ALL_DATASET_PATHS:
        print(f"--- Processing main folder: {dataset_path} ---")
        if not os.path.exists(dataset_path):
            print(f"Warning: Folder {dataset_path} not found. Skipping.")
            continue

        for pose_name in os.listdir(dataset_path):
            pose_folder = os.path.join(dataset_path, pose_name)
            if not os.path.isdir(pose_folder):
                continue

            print(f"Processing pose: {pose_name}...")
            for image_name in os.listdir(pose_folder):
                image_path = os.path.join(pose_folder, image_name)
                
                try:
                    image = cv2.imread(image_path)
                    if image is None:
                        print(f"Warning: Could not read image {image_path}. Skipping.")
                        continue

                    results = pose_detector.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

                    if results.pose_landmarks:
                        landmarks = results.pose_landmarks.landmark
                        row = [pose_name]
                        for lm in landmarks:
                            row.extend([lm.x, lm.y, lm.z, lm.visibility])
                        
                        writer.writerow(row)
                except Exception as e:
                    print(f"Could not process {image_path}: {e}")

print(f"\n✅ All folders processed! Dataset created at: {OUTPUT_CSV_FILE}")