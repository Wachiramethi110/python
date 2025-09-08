from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# 1. โหลด dataset ใบหน้า (LFW people)
faces = fetch_lfw_people(min_faces_per_person=60, resize=0.4)
X = faces.data  # ข้อมูลภาพ (pixels => vector)
y = faces.target  # label ชื่อบุคคล

print("Shape ของข้อมูล:", X.shape)

# 2. ลดมิติด้วย PCA เหลือ 2 มิติ
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print("Shape หลัง PCA:", X_pca.shape)

# 3. วาดกราฟ scatter
plt.figure(figsize=(12, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="tab10", s=30, alpha=0.7)
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title("ผลของการลดมิติใบหน้าด้วย PCA (LFW dataset)")
plt.colorbar(scatter, label="บุคคลที่แตกต่างกัน")
plt.show()
