import cv2
import os

# โฟลเดอร์เก็บภาพ
folder = "saved_images"
files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg",".png",".jpeg"))]

if not files:
    print("❌ ไม่พบไฟล์ภาพในโฟลเดอร์")
    exit()

# โหลดภาพแรก
path = os.path.join(folder, files[2])
print(f"กำลังโหลดภาพ: {path}")
img = cv2.imread(path)

#  แปลงเป็น grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#  ลด noise ด้วย GaussianBlur
blur = cv2.GaussianBlur(gray, (5,5), 2)

#  หาเส้นขอบด้วย Canny
edges = cv2.Canny(blur, 50, 150)

#  ตรวจจับใบหน้าด้วย Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
faces = face_cascade.detectMultiScale(gray, 1.1, 4)

# วาดกรอบรอบใบหน้า
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x,y), (x+w, y+h), (255,0,0), 2)
    cv2.putText(img, "Human Face", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

print(f"✅ พบใบหน้า {len(faces)} ใบหน้า")

# แสดงผล
cv2.imshow("Original", img)
cv2.imshow("Gray", gray)
cv2.imshow("Blur", blur)
cv2.imshow("Edges", edges)
cv2.waitKey(0)
cv2.destroyAllWindows()
