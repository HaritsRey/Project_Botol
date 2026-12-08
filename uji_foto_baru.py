import sys
import cv2
import joblib
import pandas as pd
from fitur import ekstrak, FITUR

# Model adalah Pipeline (StandardScaler + SVM) -> scaling otomatis, JANGAN scaling lagi manual
model = joblib.load('model_svm_botol.pkl')


def prediksi_botol(img_path):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Foto '{img_path}' tidak ditemukan!")
        return
    f = ekstrak(img)
    if f is None:
        print("Objek botol tidak terdeteksi / segmentasi gagal!")
        return
    X = pd.DataFrame([f], columns=FITUR)
    pred = model.predict(X)[0]
    label = "PLASTIK" if pred == 0 else "KACA"
    print("====================================")
    print(f"Hasil Prediksi ({img_path}): BOTOL {label}")
    print("====================================")


if __name__ == '__main__':
    # Pemakaian: python uji_foto_baru.py "dataset/kaca/kecil (1).jpg"
    prediksi_botol(sys.argv[1] if len(sys.argv) > 1 else 'dataset/kaca/kecil (1).jpg')
