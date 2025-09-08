# ระบบวิเคราะห์ใบหน้าด้วย PCA (Principal Component Analysis)

## คำอธิบาย
โปรแกรมนี้ใช้เทคนิค PCA (Principal Component Analysis) ในการวิเคราะห์และจำแนกใบหน้าจากภาพ โดยมีการลดมิติข้อมูลและสร้างโมเดล Machine Learning สำหรับการจำแนกใบหน้า

## คุณสมบัติ
- โหลดข้อมูลภาพใบหน้า (LFW dataset หรือข้อมูลตัวอย่าง)
- ใช้ PCA ลดมิติข้อมูลจาก 2914 features เป็น 100 components
- แสดงภาพ PCA components (Eigenfaces)
- ฝึกโมเดล SVM สำหรับการจำแนกใบหน้า
- สร้างภาพ 2D projection แสดงการกระจายของข้อมูล
- ประเมินผลการจำแนกด้วยความแม่นยำ

## การติดตั้ง
```bash
pip install -r requirements.txt
```

## การใช้งาน
```bash
python pca.py
```

## ไฟล์ที่สร้างขึ้น
- `pca_components.png`: ภาพแสดง PCA components (Eigenfaces)
- `pca_2d_projection.png`: ภาพแสดงการกระจายข้อมูลใน 2D space

## ข้อมูลที่ใช้
- ข้อมูลจริง: LFW (Labeled Faces in the Wild) dataset
- ข้อมูลตัวอย่าง: 200 ภาพจำลอง (5 คน, 40 ภาพต่อคน)

## ผลลัพธ์
- ความแม่นยำในการจำแนกใบหน้า
- รายงานการจำแนกแบบละเอียด (precision, recall, f1-score)
- ภาพแสดงผลการวิเคราะห์ PCA
