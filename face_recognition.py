import cv2

# تحميل مصنف التعرف على الوجوه
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# تشغيل الكاميرا
camera = cv2.VideoCapture(0)

while True:
    # التقاط الصورة من الكاميرا
    ret, frame = camera.read()
    if not ret:
        break

    # تحويل الصورة إلى تدرج رمادي
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # اكتشاف الوجوه
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # رسم مستطيل حول الوجه
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # عرض الصورة
    cv2.imshow('Face Recognition', frame)

    # الخروج عند الضغط على q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# إغلاق الكاميرا والنوافذ
camera.release()
cv2.destroyAllWindows()