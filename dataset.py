import cv2
import os

nama = input("Masukkan nama orang (contoh: Budi): ").strip()
folder_simpan = os.path.join("dataset", nama)
os.makedirs(folder_simpan, exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

cap = cv2.VideoCapture(0)
jumlah = 0
target_foto = 30

print("Arahkan wajah ke kamera. Tekan 'q' untuk berhenti lebih awal.")

while jumlah < target_foto:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

    for (x, y, w, h) in faces:
        # Potong wajah, ratakan cahaya (CLAHE), lalu resize ke 128x128
        wajah = gray[y:y+h, x:x+w]
        wajah = clahe.apply(wajah)
        wajah = cv2.resize(wajah, (128, 128))

        jumlah += 1
        cv2.imwrite(os.path.join(folder_simpan, f"{jumlah:02d}.jpg"), wajah)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"Foto: {jumlah}/{target_foto}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Ambil Dataset Wajah", frame)
    if cv2.waitKey(150) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Selesai! {jumlah} foto tersimpan di {folder_simpan}")