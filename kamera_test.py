import cv2
from ultralytics import YOLO

model = YOLO('best.pt')

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("HATA: Kamera açılamadı!")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Görüntü alınamıyor...")
        break

    frame = cv2.flip(frame, 1)

    sonuclar = model(frame, conf=0.70)

    islenmis_kare = sonuclar[0].plot()

    cv2.imshow("Otonom Inis Hedefi", islenmis_kare)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()