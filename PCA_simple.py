"""
Workshop: ลดมิติใบหน้าด้วย PCA และวิเคราะห์ความใกล้เคียง (เวอร์ชันง่าย)
================================================================

โปรแกรมนี้ใช้เทคนิค PCA (Principal Component Analysis) ในการลดมิติข้อมูลภาพใบหน้า
และแสดงผลการกระจายของข้อมูลใน 2D space เพื่อดูความใกล้เคียงระหว่างบุคคลต่างๆ

เวอร์ชันนี้ใช้ข้อมูลตัวอย่างเพื่อให้ทดสอบได้เร็วขึ้น
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def create_sample_face_data():
    """
    สร้างข้อมูลภาพใบหน้าจำลองสำหรับการทดสอบ
    
    Returns:
        X: ข้อมูลภาพ (pixels as vectors)
        y: ป้ายกำกับ (ชื่อบุคคล)
        target_names: ชื่อบุคคล
    """
    print("กำลังสร้างข้อมูลภาพใบหน้าจำลอง...")
    
    np.random.seed(42)
    n_samples = 200
    n_features = 62 * 47  # ขนาดรูปภาพ 62x47 pixels
    n_people = 5
    
    # สร้างข้อมูลพื้นฐาน
    X = np.random.randn(n_samples, n_features)
    y = np.repeat(range(n_people), n_samples // n_people)
    target_names = [f"Person_{i+1}" for i in range(n_people)]
    
    print(f"ขนาดข้อมูล: {X.shape}")
    print(f"ขนาดที่คาดหวัง: {n_features} features")
    
    # เพิ่มรูปแบบที่คล้ายใบหน้าให้แต่ละคน
    for person_id in range(n_people):
        mask = y == person_id
        
        # สร้างรูปแบบเฉพาะของแต่ละคน
        center_x = 31 + np.random.normal(0, 3)  # จุดกึ่งกลางใบหน้า
        center_y = 23 + np.random.normal(0, 2)
        
        for i in range(len(X[mask])):
            sample_idx = np.where(mask)[0][i]
            sample = X[sample_idx]
            
            # เพิ่มรูปแบบวงกลม (ใบหน้า)
            for x in range(62):
                for y in range(47):
                    idx = x * 47 + y
                    dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                    
                    if dist < 15:  # ภายในวงกลมใบหน้า
                        sample[idx] += np.random.normal(0, 0.3)
                    elif dist < 25:  # ขอบใบหน้า
                        sample[idx] += np.random.normal(0, 0.1)
            
            # เพิ่มรูปแบบเฉพาะของแต่ละคน
            if person_id == 0:  # คนที่ 1 - ใบหน้ากลม
                for x in range(25, 37):
                    for y in range(15, 31):
                        idx = x * 47 + y
                        sample[idx] += 0.2
            elif person_id == 1:  # คนที่ 2 - ใบหน้ายาว
                for x in range(28, 34):
                    for y in range(10, 36):
                        idx = x * 47 + y
                        sample[idx] += 0.2
            elif person_id == 2:  # คนที่ 3 - ใบหน้ากว้าง
                for x in range(22, 40):
                    for y in range(18, 28):
                        idx = x * 47 + y
                        sample[idx] += 0.2
    
    print(f"สร้างข้อมูลสำเร็จ!")
    print(f"จำนวนภาพ: {X.shape[0]} รูป")
    print(f"จำนวน pixels ต่อรูป: {X.shape[1]} pixels")
    print(f"จำนวนบุคคล: {len(target_names)} คน")
    print(f"ขนาดรูปภาพ: 62 x 47 pixels")
    
    return X, y, target_names

def preprocess_data(X):
    """
    เตรียมข้อมูลสำหรับการวิเคราะห์ PCA
    
    Args:
        X: ข้อมูลภาพดิบ
        
    Returns:
        X_scaled: ข้อมูลที่ปรับขนาดแล้ว
        scaler: object สำหรับปรับขนาดข้อมูล
    """
    print("กำลังเตรียมข้อมูล...")
    
    # ปรับขนาดข้อมูลให้เป็นมาตรฐาน (mean=0, std=1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("การปรับขนาดข้อมูลเสร็จสิ้น")
    return X_scaled, scaler

def apply_pca(X, n_components=2):
    """
    ใช้ PCA ลดมิติข้อมูล
    
    Args:
        X: ข้อมูลที่ปรับขนาดแล้ว
        n_components: จำนวนมิติที่ต้องการลดเหลือ
        
    Returns:
        X_pca: ข้อมูลหลังลดมิติ
        pca: object PCA
    """
    print(f"กำลังใช้ PCA ลดมิติเป็น {n_components} มิติ...")
    
    # สร้าง PCA object
    pca = PCA(n_components=n_components)
    
    # ใช้ PCA กับข้อมูล
    X_pca = pca.fit_transform(X)
    
    # แสดงข้อมูลการอธิบายความแปรปรวน
    explained_variance_ratio = pca.explained_variance_ratio_
    print(f"อธิบายความแปรปรวน:")
    for i, ratio in enumerate(explained_variance_ratio):
        print(f"  Component {i+1}: {ratio:.3f} ({ratio*100:.1f}%)")
    
    total_variance = np.sum(explained_variance_ratio)
    print(f"รวมทั้งหมด: {total_variance:.3f} ({total_variance*100:.1f}%)")
    
    return X_pca, pca

def visualize_pca_results(X_pca, y, target_names):
    """
    แสดงผลการวิเคราะห์ PCA ในรูปแบบ scatter plot
    
    Args:
        X_pca: ข้อมูลหลังลดมิติ
        y: ป้ายกำกับ
        target_names: ชื่อบุคคล
    """
    print("กำลังสร้างกราฟแสดงผล...")
    
    # สร้างกราฟ
    plt.figure(figsize=(12, 8))
    
    # สร้าง scatter plot
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], 
                         c=y, cmap='tab10', s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
    
    # ตั้งค่ากราฟ
    plt.xlabel("First Principal Component", fontsize=12, fontweight='bold')
    plt.ylabel("Second Principal Component", fontsize=12, fontweight='bold')
    plt.title("ผลของการลดมิติใบหน้าด้วย PCA\n(ข้อมูลจำลอง)", fontsize=14, fontweight='bold')
    
    # เพิ่ม colorbar
    cbar = plt.colorbar(scatter, label="บุคคลที่แตกต่างกัน")
    cbar.set_label("บุคคลที่แตกต่างกัน", fontsize=12)
    
    # เพิ่ม grid
    plt.grid(True, alpha=0.3)
    
    # เพิ่ม legend
    unique_labels = np.unique(y)
    for i, label in enumerate(unique_labels):
        plt.scatter([], [], c=plt.cm.tab10(i), label=target_names[i], s=50)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # ปรับ layout
    plt.tight_layout()
    
    # บันทึกกราฟ
    plt.savefig('pca_face_analysis_simple.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("บันทึกกราฟเป็น pca_face_analysis_simple.png")

def analyze_clusters(X_pca, y, target_names):
    """
    วิเคราะห์การกระจายของข้อมูลในแต่ละกลุ่ม
    
    Args:
        X_pca: ข้อมูลหลังลดมิติ
        y: ป้ายกำกับ
        target_names: ชื่อบุคคล
    """
    print("\n=== การวิเคราะห์การกระจายข้อมูล ===")
    
    # คำนวณสถิติสำหรับแต่ละบุคคล
    unique_labels = np.unique(y)
    
    for i, label in enumerate(unique_labels):
        mask = y == label
        person_data = X_pca[mask]
        person_name = target_names[i]
        
        # คำนวณค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐาน
        mean_x = np.mean(person_data[:, 0])
        mean_y = np.mean(person_data[:, 1])
        std_x = np.std(person_data[:, 0])
        std_y = np.std(person_data[:, 1])
        
        print(f"\n{person_name}:")
        print(f"  จำนวนภาพ: {len(person_data)} รูป")
        print(f"  ตำแหน่งเฉลี่ย: ({mean_x:.2f}, {mean_y:.2f})")
        print(f"  การกระจาย: σx={std_x:.2f}, σy={std_y:.2f}")

def show_sample_images(X, y, target_names, n_samples=5):
    """
    แสดงภาพตัวอย่างของแต่ละคน
    
    Args:
        X: ข้อมูลภาพ
        y: ป้ายกำกับ
        target_names: ชื่อบุคคล
        n_samples: จำนวนภาพตัวอย่างต่อคน
    """
    print("\n=== ภาพตัวอย่างของแต่ละคน ===")
    
    unique_labels = np.unique(y)
    fig, axes = plt.subplots(len(unique_labels), n_samples, figsize=(15, 8))
    
    if len(unique_labels) == 1:
        axes = axes.reshape(1, -1)
    
    for i, label in enumerate(unique_labels):
        mask = y == label
        person_data = X[mask]
        person_name = target_names[i]
        
        for j in range(min(n_samples, len(person_data))):
            # แปลงข้อมูลกลับเป็นรูปภาพ (62x47 pixels)
            image = person_data[j].reshape(62, 47)
            axes[i, j].imshow(image, cmap='gray')
            axes[i, j].set_title(f"{person_name} - {j+1}")
            axes[i, j].axis('off')
    
    plt.suptitle("ภาพตัวอย่างของแต่ละคน", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('sample_faces.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("บันทึกภาพตัวอย่างเป็น sample_faces.png")

def main():
    """ฟังก์ชันหลัก"""
    print("=" * 70)
    print("Workshop: ลดมิติใบหน้าด้วย PCA และวิเคราะห์ความใกล้เคียง")
    print("เวอร์ชันง่าย - ใช้ข้อมูลจำลอง")
    print("=" * 70)
    
    # 1. สร้างข้อมูลตัวอย่าง
    X, y, target_names = create_sample_face_data()
    
    # 2. แสดงภาพตัวอย่าง
    show_sample_images(X, y, target_names, n_samples=3)
    
    # 3. เตรียมข้อมูล
    X_scaled, scaler = preprocess_data(X)
    
    # 4. ใช้ PCA
    X_pca, pca = apply_pca(X_scaled, n_components=2)
    
    # 5. แสดงผล
    visualize_pca_results(X_pca, y, target_names)
    
    # 6. วิเคราะห์การกระจายข้อมูล
    analyze_clusters(X_pca, y, target_names)
    
    print("\n" + "=" * 70)
    print("การวิเคราะห์เสร็จสิ้น!")
    print("ไฟล์ที่สร้าง:")
    print("- sample_faces.png: ภาพตัวอย่างของแต่ละคน")
    print("- pca_face_analysis_simple.png: กราฟแสดงผล PCA")
    print("=" * 70)

if __name__ == "__main__":
    main()
