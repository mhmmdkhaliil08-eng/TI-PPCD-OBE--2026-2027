import os
import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

dataset_path = "dataset"
X, y = [], []

print("Mengekstrak fitur HOG dari dataset...")

for nama in os.listdir(dataset_path):
    folder_orang = os.path.join(dataset_path, nama)
    if not os.path.isdir(folder_orang):
        continue

    for file in os.listdir(folder_orang):
        img_path = os.path.join(folder_orang, file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        img = cv2.resize(img, (128, 128))
        fitur = hog(
            img,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )
        X.append(fitur)
        y.append(nama)

X = np.array(X)
y = np.array(y)

if len(set(y)) < 2:
    raise ValueError("Minimal harus ada 2 orang berbeda di folder dataset/ untuk melatih SVM.")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Melatih model SVM...")
model = SVC(kernel="linear", probability=True, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"\nAkurasi Test Set: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(classification_report(y_test, y_pred))

joblib.dump(model, "model_hog_svm.pkl")
print("Model berhasil disimpan ke model_hog_svm.pkl")