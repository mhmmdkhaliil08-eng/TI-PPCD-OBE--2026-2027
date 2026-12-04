import cv2
import os
import joblib
import pandas as pd
from datetime import datetime
from skimage.feature import hog

model = joblib.load("model_hog_svm.pkl")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

file_absen = "absensi.csv"
THRESHOLD = 0.65  # Ambang batas kepercayaan (65%)

def catat_absensi(nama):
    sekarang = datetime.now()
    tanggal = sekarang.strftime("%Y-%m-%d")
    jam = sekarang.strftime("%H:%M:%S")

    if os.path.exists(file_absen):
        df = pd.read_csv(file_absen)
    else:
        df = pd.DataFrame(columns=["Nama", "Tanggal", "Jam"])

    # Cek agar tidak tercatat ganda di hari yang sama
    sudah_absen = ((df["Nama"] == nama) & (df["Tanggal"] == tanggal)).any()
    if not sudah_absen:
        baru = pd.DataFrame([[nama, tanggal, jam]], columns=["Nama", "Tanggal", "Jam"])
        df = pd.concat([df, baru], ignore_index=True)
        df.to_csv(file_absen, index=False)
        print(f"[TERCATAT] {nama} hadir pada {tanggal} {jam}")

cap = cv2.VideoCapture(0)
print("Sistem Absensi Aktif. Tekan 'q' untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

    for (x, y, w, h) in faces:
        wajah = gray[y:y+h, x:x+w]
        wajah = clahe.apply(wajah)
        wajah = cv2.resize(wajah, (128, 128))

        fitur = hog(
            wajah,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        ).reshape(1, -1)

        probs = model.predict_proba(fitur)[0]
        idx_max = probs.argmax()
        kepercayaan = probs[idx_max]

        if kepercayaan >= THRESHOLD:
            nama = model.classes_[idx_max]
            warna = (0, 255, 0)
            label = f"{nama} ({kepercayaan*100:.1f}%)"
            catat_absensi(nama)
        else:
            warna = (0, 0, 255)
            label = f"Unknown ({kepercayaan*100:.1f}%)"

        cv2.rectangle(frame, (x, y), (x+w, y+h), warna, 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, warna, 2)

    cv2.imshow("Sistem Kehadiran Wajah (HOG + SVM)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()