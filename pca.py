import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_face_data():
    """โหลดข้อมูลภาพใบหน้า LFW"""
    print("กำลังโหลดข้อมูลภาพใบหน้า...")
    try:
        # ลองใช้ชื่อ dataset ที่ถูกต้อง
        dataset = fetch_openml(name='lfw_people', version=1, as_frame=False, parser='auto')
        X = dataset.data
        y = dataset.target
        print(f"โหลดข้อมูลสำเร็จ: {X.shape[0]} ภาพ, {X.shape[1]} features")
        return X, y
    except Exception as e:
        print(f"เกิดข้อผิดพลาดในการโหลดข้อมูล: {e}")
        print("กำลังลองใช้ข้อมูลตัวอย่างแทน...")
        return create_sample_data()

def create_sample_data():
    """สร้างข้อมูลตัวอย่างสำหรับการทดสอบ PCA"""
    print("กำลังสร้างข้อมูลตัวอย่าง...")
    
    # สร้างข้อมูลภาพใบหน้าจำลอง (100 ภาพ, 2914 features = 62x47 pixels)
    np.random.seed(42)
    n_samples = 200
    n_features = 62 * 47  # ขนาดรูปภาพ LFW
    
    # สร้างข้อมูลที่มีโครงสร้างคล้ายใบหน้า
    X = np.random.randn(n_samples, n_features)
    
    # เพิ่มรูปแบบที่คล้ายใบหน้า
    for i in range(n_samples):
        # สร้างรูปแบบวงกลม (ใบหน้า)
        center_x, center_y = 31, 23  # จุดกึ่งกลาง
        for x in range(62):
            for y in range(47):
                idx = x * 47 + y
                dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                if dist < 20:  # ภายในวงกลม
                    X[i, idx] += np.random.normal(0, 0.5)
    
    # สร้างป้ายกำกับ (5 คน, 40 ภาพต่อคน)
    y = np.repeat(range(5), 40)
    
    print(f"สร้างข้อมูลตัวอย่างสำเร็จ: {X.shape[0]} ภาพ, {X.shape[1]} features")
    return X, y

def preprocess_data(X, y):
    """เตรียมข้อมูลสำหรับการวิเคราะห์ PCA"""
    print("กำลังเตรียมข้อมูล...")
    
    # กรองข้อมูลที่มีป้ายกำกับชัดเจน
    mask = y != -1
    X_clean = X[mask]
    y_clean = y[mask]
    
    # เลือกเฉพาะคนที่มีภาพมากกว่า 10 รูป
    unique_labels, counts = np.unique(y_clean, return_counts=True)
    valid_labels = unique_labels[counts >= 10]
    
    mask_valid = np.isin(y_clean, valid_labels)
    X_final = X_clean[mask_valid]
    y_final = y_clean[mask_valid]
    
    print(f"ข้อมูลหลังการกรอง: {X_final.shape[0]} ภาพ, {len(valid_labels)} คน")
    
    return X_final, y_final

def apply_pca(X, n_components=100):
    """ใช้ PCA ลดมิติข้อมูล"""
    print(f"กำลังใช้ PCA ลดมิติเป็น {n_components} components...")
    
    # ปรับขนาดข้อมูลให้เป็นมาตรฐาน
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # ใช้ PCA
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    
    # แสดงข้อมูลการอธิบายความแปรปรวน
    explained_variance_ratio = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance_ratio)
    
    print(f"อธิบายความแปรปรวน: {explained_variance_ratio[:10].sum():.3f} (10 components แรก)")
    print(f"อธิบายความแปรปรวน: {cumulative_variance[-1]:.3f} (ทั้งหมด)")
    
    return X_pca, pca, scaler

def visualize_pca_components(pca, n_components=16):
    """แสดงภาพของ PCA components"""
    print("กำลังสร้างภาพ PCA components...")
    
    # สร้าง subplot สำหรับแสดง components
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.ravel()
    
    for i in range(min(n_components, 16)):
        # แปลง component กลับเป็นรูปภาพ
        component = pca.components_[i].reshape(62, 47)  # ขนาดรูปภาพ LFW
        axes[i].imshow(component, cmap='gray')
        axes[i].set_title(f'Component {i+1}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('pca_components.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("บันทึกภาพ PCA components เป็น pca_components.png")

def train_face_recognition_model(X_pca, y):
    """ฝึกโมเดลจำแนกใบหน้า"""
    print("กำลังฝึกโมเดลจำแนกใบหน้า...")
    
    # แบ่งข้อมูลเป็น train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X_pca, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # ใช้ SVM สำหรับการจำแนก
    svm_model = SVC(kernel='rbf', C=1.0, gamma='scale')
    svm_model.fit(X_train, y_train)
    
    # ทำนายผล
    y_pred = svm_model.predict(X_test)
    
    # ประเมินผล
    accuracy = accuracy_score(y_test, y_pred)
    print(f"ความแม่นยำ: {accuracy:.3f}")
    
    return svm_model, X_test, y_test, y_pred

def visualize_results(X_pca, y, pca, svm_model):
    """แสดงผลการวิเคราะห์ PCA"""
    print("กำลังสร้างภาพแสดงผล...")
    
    # สร้าง 2D projection ของข้อมูล
    pca_2d = PCA(n_components=2)
    X_2d = pca_2d.fit_transform(X_pca)
    
    # แสดงการกระจายของข้อมูลใน 2D
    plt.figure(figsize=(12, 8))
    
    # เลือกแสดงเฉพาะ 10 คนแรก
    unique_labels = np.unique(y)
    colors = plt.cm.tab10(np.linspace(0, 1, min(10, len(unique_labels))))
    
    for i, label in enumerate(unique_labels[:10]):
        mask = y == label
        plt.scatter(X_2d[mask, 0], X_2d[mask, 1], 
                   c=[colors[i]], label=f'Person {int(label)}', alpha=0.7)
    
    plt.xlabel('First Principal Component')
    plt.ylabel('Second Principal Component')
    plt.title('PCA 2D Projection of Face Data')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('pca_2d_projection.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("บันทึกภาพ 2D projection เป็น pca_2d_projection.png")

def main():
    """ฟังก์ชันหลัก"""
    print("=== ระบบวิเคราะห์ใบหน้าด้วย PCA ===\n")
    
    # 1. โหลดข้อมูล
    X, y = load_face_data()
    if X is None:
        return
    
    # 2. เตรียมข้อมูล
    X_processed, y_processed = preprocess_data(X, y)
    
    # 3. ใช้ PCA
    X_pca, pca_model, scaler = apply_pca(X_processed, n_components=100)
    
    # 4. แสดง PCA components
    visualize_pca_components(pca_model, n_components=16)
    
    # 5. ฝึกโมเดลจำแนกใบหน้า
    svm_model, X_test, y_test, y_pred = train_face_recognition_model(X_pca, y_processed)
    
    # 6. แสดงผลการวิเคราะห์
    visualize_results(X_pca, y_processed, pca_model, svm_model)
    
    # 7. แสดงรายงานการจำแนก
    print("\n=== รายงานการจำแนกใบหน้า ===")
    print(classification_report(y_test, y_pred))
    
    print("\n=== การวิเคราะห์เสร็จสิ้น ===")
    print("ไฟล์ที่สร้างขึ้น:")
    print("- pca_components.png: ภาพแสดง PCA components")
    print("- pca_2d_projection.png: ภาพแสดงการกระจายข้อมูลใน 2D")

if __name__ == "__main__":
    main()