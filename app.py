import os
import cv2
import time
import shutil
import joblib
import threading
import numpy as np
import pandas as pd
import base64
from typing import List
from datetime import datetime
from fastapi import FastAPI, Request, Form, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline 
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = FastAPI(title="Sistem Kehadiran Wajah HOG + SVM")

os.makedirs("dataset", exist_ok=True)
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

DATASET_DIR = "dataset"
MODEL_PATH = "model_hog_svm.pkl"
ABSENSI_PATH = "absensi.csv"
THRESHOLD = 0.50
CONFIRM_FRAMES = 5

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# State kamera & model (thread-safe)
cam_lock = threading.Lock()
camera = None
camera_mode = "idle"  # "idle" | "absensi" | "capture"
latest_gray_frame = None

model_lock = threading.Lock()
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

# Tracker konfirmasi beruntun absensi
last_pred_name = None
confirm_count = 0

# State auto-capture di modal
capture_state = {
    "auto_active": False,
    "nama": "",
    "captured": 0,
    "target": 25,
    "last_shot_time": 0.0,
    "flash_until": 0.0,
}


def crop_inner_face(gray_img, x, y, w, h):
    h_img, w_img = gray_img.shape[:2]
    y1 = max(0, y + int(0.18 * h))
    y2 = min(h_img, y + int(0.95 * h))
    x1 = max(0, x + int(0.12 * w))
    x2 = min(w_img, x + int(0.88 * w))
    wajah = gray_img[y1:y2, x1:x2]
    if wajah.size == 0:
        wajah = gray_img[y:y + h, x:x + w]
    wajah = clahe.apply(wajah)
    return cv2.resize(wajah, (128, 128))


def extract_hog(img_128):
    return hog(
        img_128,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )


def augment_image(img, extra=False):
    
    augmented = [img, cv2.flip(img, 1)]
    h, w = img.shape[:2]
    center = (w // 2, h // 2)

    
    for angle in (-8, -4, 4, 8):
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        augmented.append(cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE))

    
    augmented.append(cv2.convertScaleAbs(img, alpha=1.15, beta=15))
    augmented.append(cv2.convertScaleAbs(img, alpha=0.85, beta=-15))
    augmented.append(cv2.GaussianBlur(img, (3, 3), 0))  # Simulasi blur webcam

    if extra:
        
        for scale in (0.93, 1.07):
            M = cv2.getRotationMatrix2D(center, 0, scale)
            augmented.append(cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
        for dx, dy in [(-4, 0), (4, 0), (0, -4), (0, 4)]:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            augmented.append(cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
        
        augmented.append(cv2.flip(cv2.convertScaleAbs(img, alpha=0.85, beta=-15), 1))
        augmented.append(cv2.flip(cv2.GaussianBlur(img, (3, 3), 0), 1))

    return augmented


def count_person_photos(safe_name: str) -> int:
    folder = os.path.join(DATASET_DIR, safe_name)
    if not os.path.isdir(folder):
        return 0
    return len([f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))])


def save_face_photo(safe_name: str, wajah_128) -> int:
    folder = os.path.join(DATASET_DIR, safe_name)
    os.makedirs(folder, exist_ok=True)
    idx = count_person_photos(safe_name) + 1
    filename = f"{idx:03d}_{int(time.time() * 1000)}.jpg"
    cv2.imwrite(os.path.join(folder, filename), wajah_128)
    return idx


def catat_absensi(nama: str):
    sekarang = datetime.now()
    tanggal = sekarang.strftime("%Y-%m-%d")
    jam = sekarang.strftime("%H:%M:%S")

    if os.path.exists(ABSENSI_PATH) and os.path.getsize(ABSENSI_PATH) > 0:
        df = pd.read_csv(ABSENSI_PATH)
    else:
        df = pd.DataFrame(columns=["Nama", "Tanggal", "Jam"])

    sudah_absen = ((df["Nama"] == nama) & (df["Tanggal"] == tanggal)).any()
    if not sudah_absen:
        baru = pd.DataFrame([[nama, tanggal, jam]], columns=["Nama", "Tanggal", "Jam"])
        df = pd.concat([df, baru], ignore_index=True)
        df.to_csv(ABSENSI_PATH, index=False)


def open_camera_unlocked():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
    return camera


def release_camera_unlocked():
    global camera, camera_mode, latest_gray_frame
    camera_mode = "idle"
    latest_gray_frame = None
    capture_state["auto_active"] = False
    if camera is not None:
        camera.release()
        camera = None


def generate_absensi_frames():
    global last_pred_name, confirm_count
    frame_idx = 0
    cached_results = []  

    while camera_mode == "absensi":
        with cam_lock:
            if camera_mode != "absensi" or camera is None or not camera.isOpened():
                break
            ret, frame = camera.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        frame_idx += 1

        if frame_idx % 3 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(90, 90)
            )
            cached_results = []

            if len(faces) == 0:
                last_pred_name = None
                confirm_count = 0

            with model_lock:
                current_model = model

            for (x, y, w, h) in faces:
                wajah = crop_inner_face(gray, x, y, w, h)

                if current_model is None:
                    warna = (0, 165, 255)
                    label = "Model belum dilatih"
                else:
                    fitur = extract_hog(wajah).reshape(1, -1)
                    probs = current_model.predict_proba(fitur)[0]
                    idx_max = int(np.argmax(probs))
                    conf = float(probs[idx_max])
                    pred_name = str(current_model.classes_[idx_max])

                    if conf >= THRESHOLD:
                        if pred_name == last_pred_name:
                            confirm_count += 1
                        else:
                            last_pred_name = pred_name
                            confirm_count = 1

                        if confirm_count >= CONFIRM_FRAMES:
                            warna = (0, 255, 0)
                            label = f"{pred_name} ({conf * 100:.1f}%) - HADIR"
                            catat_absensi(pred_name)
                        else:
                            warna = (0, 255, 255)
                            label = f"Verifikasi {pred_name} ({confirm_count}/{CONFIRM_FRAMES})"
                    else:
                        last_pred_name = None
                        confirm_count = 0
                        warna = (0, 0, 255)
                        label = f"Unknown ({conf * 100:.1f}%)"

                cached_results.append((x, y, w, h, warna, label))

        # Gambar kotak dari hasil terakhir di setiap frame
        for (x, y, w, h, warna, label) in cached_results:
            cv2.rectangle(frame, (x, y), (x + w, y + h), warna, 2)
            cv2.putText(
                frame, label, (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, warna, 2
            )

        _, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
        )


def generate_capture_frames():
    
    global latest_gray_frame
    while camera_mode == "capture":
        with cam_lock:
            if camera_mode != "capture" or camera is None or not camera.isOpened():
                break
            ret, frame = camera.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        latest_gray_frame = gray

        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5, minSize=(90, 90)
        )

        now = time.time()
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])

            if capture_state["auto_active"] and capture_state["nama"]:
                if (now - capture_state["last_shot_time"]) >= 0.40:
                    wajah = crop_inner_face(gray, x, y, w, h)
                    save_face_photo(capture_state["nama"], wajah)
                    capture_state["captured"] += 1
                    capture_state["last_shot_time"] = now
                    capture_state["flash_until"] = now + 0.15

                    if capture_state["captured"] >= capture_state["target"]:
                        capture_state["auto_active"] = False

            # Gambar kotak luar (deteksi) dan kotak dalam (area crop wajah inti)
            is_flashing = now < capture_state["flash_until"]
            box_color = (0, 255, 0) if is_flashing else (255, 200, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 3 if is_flashing else 2)

            y1, y2 = y + int(0.18 * h), y + int(0.95 * h)
            x1, x2 = x + int(0.12 * w), x + int(0.88 * w)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 180), 1)

            if capture_state["auto_active"]:
                status_text = f"Merekam: {capture_state['captured']}/{capture_state['target']}"
            else:
                status_text = "Wajah Terdeteksi - Siap Ambil Foto"

            cv2.putText(
                frame, status_text, (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, box_color, 2
            )
        else:
            cv2.putText(
                frame, "Arahkan wajah ke kamera...", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2
            )

        _, buffer = cv2.imencode(".jpg", frame)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
        )


@app.on_event("shutdown")
def shutdown_event():
    with cam_lock:
        release_camera_unlocked()


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

# --- Endpoint Kamera Absensi Utama ---
@app.post("/api/camera/start")
def start_camera():
    global camera_mode
    with cam_lock:
        capture_state["auto_active"] = False
        cam = open_camera_unlocked()
        if not cam.isOpened():
            raise HTTPException(status_code=500, detail="Webcam tidak dapat dibuka.")
        camera_mode = "absensi"
    return {"status": "started"}


@app.post("/api/camera/stop")
def stop_camera():
    with cam_lock:
        release_camera_unlocked()
    return {"status": "stopped"}


@app.get("/video_feed")
def video_feed():
    if camera_mode != "absensi":
        raise HTTPException(status_code=400, detail="Kamera absensi belum aktif.")
    return StreamingResponse(
        generate_absensi_frames(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


# --- Endpoint Kamera Preview & Capture Dataset ---
@app.post("/api/capture/start-preview")
def start_capture_preview():
    global camera_mode
    with cam_lock:
        capture_state["auto_active"] = False
        cam = open_camera_unlocked()
        if not cam.isOpened():
            raise HTTPException(status_code=500, detail="Webcam tidak dapat dibuka.")
        camera_mode = "capture"
    return {"status": "preview_started"}


@app.post("/api/capture/stop-preview")
def stop_capture_preview():
    with cam_lock:
        if camera_mode == "capture":
            release_camera_unlocked()
    return {"status": "preview_stopped"}


@app.get("/capture_feed")
def capture_feed():
    if camera_mode != "capture":
        raise HTTPException(status_code=400, detail="Preview kamera dataset belum aktif.")
    return StreamingResponse(
        generate_capture_frames(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.post("/api/capture/manual")
def capture_manual_photo(nama: str = Form(...)):
    safe_name = os.path.basename(nama.strip())
    if not safe_name:
        raise HTTPException(status_code=400, detail="Masukkan nama terlebih dahulu.")
    if camera_mode != "capture" or latest_gray_frame is None:
        raise HTTPException(status_code=400, detail="Buka kamera preview terlebih dahulu.")

    gray = latest_gray_frame.copy()
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.15, minNeighbors=5, minSize=(90, 90)
    )
    if len(faces) == 0:
        raise HTTPException(status_code=400, detail="Wajah tidak terdeteksi. Pastikan wajah menghadap kamera.")

    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    wajah = crop_inner_face(gray, x, y, w, h)
    total = save_face_photo(safe_name, wajah)
    capture_state["flash_until"] = time.time() + 0.2
    return {"message": f"Foto tersimpan untuk '{safe_name}' (Total: {total} foto).", "total": total}


@app.post("/api/capture/auto-start")
def start_auto_capture(nama: str = Form(...), target: int = Form(25)):
    safe_name = os.path.basename(nama.strip())
    if not safe_name:
        raise HTTPException(status_code=400, detail="Masukkan nama terlebih dahulu.")
    if camera_mode != "capture":
        raise HTTPException(status_code=400, detail="Buka kamera preview terlebih dahulu.")

    capture_state["nama"] = safe_name
    capture_state["captured"] = 0
    capture_state["target"] = max(1, min(target, 50))
    capture_state["last_shot_time"] = 0.0
    capture_state["auto_active"] = True
    return {"status": "auto_started", "nama": safe_name, "target": capture_state["target"]}


@app.post("/api/capture/auto-stop")
def stop_auto_capture():
    capture_state["auto_active"] = False
    return {
        "status": "auto_stopped",
        "captured": capture_state["captured"],
        "nama": capture_state["nama"],
    }


@app.get("/api/capture/status")
def get_capture_status():
    return {
        "preview_active": camera_mode == "capture",
        "auto_active": capture_state["auto_active"],
        "nama": capture_state["nama"],
        "captured": capture_state["captured"],
        "target": capture_state["target"],
    }


# --- Endpoint Upload Foto Dataset ---
@app.post("/api/upload-dataset")
async def upload_dataset(nama: str = Form(...), files: List[UploadFile] = File(...)):
    safe_name = os.path.basename(nama.strip())
    if not safe_name:
        raise HTTPException(status_code=400, detail="Nama tidak boleh kosong.")
    if not files:
        raise HTTPException(status_code=400, detail="Pilih minimal 1 file foto.")

    saved = 0
    skipped = []

    for upload in files:
        content = await upload.read()
        arr = np.frombuffer(content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            skipped.append(f"{upload.filename} (bukan gambar valid)")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(50, 50)
        )
        if len(faces) == 0:
            skipped.append(f"{upload.filename} (wajah tidak terdeteksi)")
            continue

        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        wajah = crop_inner_face(gray, x, y, w, h)
        save_face_photo(safe_name, wajah)
        saved += 1

    if saved == 0:
        raise HTTPException(
            status_code=400,
            detail="Tidak ada wajah yang berhasil dideteksi dari foto yang diunggah. Pastikan wajah menghadap depan dan cukup terang."
        )

    total = count_person_photos(safe_name)
    msg = f"Berhasil menyimpan {saved} foto wajah untuk '{safe_name}' (Total: {total} foto)."
    if skipped:
        msg += f" {len(skipped)} file dilewati karena wajah tidak terdeteksi."

    return {"message": msg, "saved": saved, "skipped": skipped, "total": total}


# --- Endpoint Absensi, Dataset & Training ---
@app.get("/api/absensi")
def get_absensi():
    if not os.path.exists(ABSENSI_PATH) or os.path.getsize(ABSENSI_PATH) == 0:
        return {"records": [], "today_count": 0, "total_count": 0}

    df = pd.read_csv(ABSENSI_PATH)
    today = datetime.now().strftime("%Y-%m-%d")
    today_count = int((df["Tanggal"] == today).sum())
    records = df.iloc[::-1].to_dict(orient="records")
    return {"records": records, "today_count": today_count, "total_count": len(df)}


@app.delete("/api/absensi")
def reset_absensi():
    pd.DataFrame(columns=["Nama", "Tanggal", "Jam"]).to_csv(ABSENSI_PATH, index=False)
    return {"message": "Riwayat absensi berhasil dikosongkan."}


@app.get("/api/download-csv")
def download_csv():
    if not os.path.exists(ABSENSI_PATH):
        pd.DataFrame(columns=["Nama", "Tanggal", "Jam"]).to_csv(ABSENSI_PATH, index=False)
    return FileResponse(ABSENSI_PATH, filename="absensi.csv", media_type="text/csv")


@app.get("/api/dataset")
def list_dataset():
    people = []
    if os.path.exists(DATASET_DIR):
        for nama in sorted(os.listdir(DATASET_DIR)):
            folder = os.path.join(DATASET_DIR, nama)
            if os.path.isdir(folder):
                people.append({"nama": nama, "jumlah_foto": count_person_photos(nama)})
    return {"total_people": len(people), "people": people}


@app.delete("/api/dataset/{nama}")
def delete_dataset(nama: str):
    safe_name = os.path.basename(nama.strip())
    folder = os.path.join(DATASET_DIR, safe_name)
    if not os.path.exists(folder) or not os.path.isdir(folder):
        raise HTTPException(status_code=404, detail=f"Dataset '{safe_name}' tidak ditemukan.")
    shutil.rmtree(folder)
    return {"message": f"Dataset '{safe_name}' berhasil dihapus. Klik 'Latih Ulang Model' untuk memperbarui."}



@app.post("/api/retrain")
def retrain_model():
    global model
    X, y = [], []

    for nama in os.listdir(DATASET_DIR):
        folder = os.path.join(DATASET_DIR, nama)
        if not os.path.isdir(folder):
            continue

        files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        use_extra = len(files) <= 5  # Otomatis perbanyak variasi jika foto sedikit

        for file in files:
            img = cv2.imread(os.path.join(folder, file), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (128, 128))
            for aug in augment_image(img, extra=use_extra):
                X.append(extract_hog(aug))
                y.append(nama)

    X = np.array(X)
    y = np.array(y)
    classes = sorted(list(set(y)))

    if len(classes) < 2:
        raise HTTPException(
            status_code=400,
            detail="Minimal harus ada 2 orang berbeda di dataset untuk melatih model SVM."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95, svd_solver="full")),
    ("svm", SVC(
        kernel="rbf",
        C=3,
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=42,
    )),
    ])
    pipeline.fit(X_train, y_train)
    acc = accuracy_score(y_test, pipeline.predict(X_test)) * 100

    joblib.dump(pipeline, MODEL_PATH)
    with model_lock:
        model = pipeline

    return {
        "message": f"Model berhasil dilatih ulang! Akurasi uji: {acc:.2f}%",
        "total_samples": len(y),
        "classes": classes,
    }

@app.post("/api/recognize-photo")
async def recognize_photo(file: UploadFile = File(...)):
    with model_lock:
        current_model = model

    if current_model is None:
        raise HTTPException(status_code=400, detail="Model belum dilatih. Latih model terlebih dahulu di menu Kelola Dataset.")

    content = await file.read()
    arr = np.frombuffer(content, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="File bukan gambar yang valid.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(50, 50)
    )

    if len(faces) == 0:
        raise HTTPException(status_code=400, detail="Wajah tidak terdeteksi pada foto. Gunakan foto wajah menghadap depan yang cukup terang.")

    results = []
    for (x, y, w, h) in faces:
        wajah = crop_inner_face(gray, x, y, w, h)
        fitur = extract_hog(wajah).reshape(1, -1)
        probs = current_model.predict_proba(fitur)[0]
        idx_max = int(np.argmax(probs))
        conf = float(probs[idx_max])
        pred_name = str(current_model.classes_[idx_max])

        if conf >= THRESHOLD:
            warna = (0, 255, 0)
            label = f"{pred_name} ({conf * 100:.1f}%)"
            catat_absensi(pred_name)
            status = "HADIR"
        else:
            warna = (0, 0, 255)
            label = f"Unknown ({conf * 100:.1f}%)"
            pred_name = "Unknown"
            status = "TIDAK DIKENAL"

        cv2.rectangle(img, (x, y), (x + w, y + h), warna, 2)
        cv2.putText(
            img, label, (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, warna, 2
        )
        results.append({
            "nama": pred_name,
            "confidence": round(conf * 100, 1),
            "status": status,
        })

    _, buffer = cv2.imencode(".jpg", img)
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    return {
        "image": f"data:image/jpeg;base64,{img_b64}",
        "results": results,
    }