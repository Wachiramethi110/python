"""
Workshop: ลดมิติใบหน้าด้วย PCA และวิเคราะห์ความใกล้เคียง
ใช้รูปภาพจริงจากโฟลเดอร์ saved_images
============================================================

โปรแกรมนี้ใช้เทคนิค PCA (Principal Component Analysis) ในการลดมิติข้อมูลภาพใบหน้า
และแสดงผลการกระจายของข้อมูลใน 2D space เพื่อดูความใกล้เคียงระหว่างบุคคลต่างๆ

ใช้รูปภาพจริงจากโฟลเดอร์ saved_images
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from PIL import Image
import os
import glob
import warnings
warnings.filterwarnings('ignore')

def load_real_images(image_folder='saved_images'):
    """
    โหลดรูปภาพจริงจากโฟลเดอร์
    
    Args:
        image_folder: ชื่อโฟลเดอร์ที่มีรูปภาพ
        
    Returns:
        X: ข้อมูลภาพ (pixels as vectors)
        y: ป้ายกำกับ (ชื่อไฟล์)
        image_files: รายการไฟล์รูปภาพ
        original_images: รูปภาพต้นฉบับ
    """
    print(f"กำลังโหลดรูปภาพจากโฟลเดอร์ {image_folder}...")
    
    # หาไฟล์รูปภาพทั้งหมด
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(image_folder, ext)))
        image_files.extend(glob.glob(os.path.join(image_folder, ext.upper())))
    
    if not image_files:
        print(f"ไม่พบรูปภาพในโฟลเดอร์ {image_folder}")
        return None, None, None, None
    
    print(f"พบรูปภาพ {len(image_files)} ไฟล์")
    
    # โหลดและประมวลผลรูปภาพ
    images = []
    original_images = []
    target_names = []
    
    for i, image_path in enumerate(image_files):
        try:
            # โหลดรูปภาพ
            img = Image.open(image_path)
            
            # แปลงเป็น grayscale
            if img.mode != 'L':
                img = img.convert('L')
            
            # ปรับขนาดรูปภาพให้เท่ากัน (62x47 pixels)
            img_resized = img.resize((47, 62), Image.Resampling.LANCZOS)
            
            # แปลงเป็น numpy array
            img_array = np.array(img_resized)
            
            # แปลงเป็น vector
            img_vector = img_array.flatten()
            
            images.append(img_vector)
            original_images.append(img_array)
            target_names.append(f"Image_{i+1}")
            
            print(f"โหลดสำเร็จ: {os.path.basename(image_path)} -> ขนาด {img_array.shape}")
            
        except Exception as e:
            print(f"เกิดข้อผิดพลาดในการโหลด {image_path}: {e}")
            continue
    
    if not images:
        print("ไม่สามารถโหลดรูปภาพได้")
        return None, None, None, None
    
    # แปลงเป็น numpy array
    X = np.array(images)
    y = np.arange(len(images))  # แต่ละรูปเป็นคนละคน
    
    print(f"โหลดรูปภาพสำเร็จ!")
    print(f"จำนวนรูปภาพ: {X.shape[0]} รูป")
    print(f"จำนวน pixels ต่อรูป: {X.shape[1]} pixels")
    print(f"ขนาดรูปภาพ: 62 x 47 pixels")
    
    return X, y, target_names, original_images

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
        target_names: ชื่อรูปภาพ
    """
    print("กำลังสร้างกราฟแสดงผล...")
    
    # สร้างกราฟ
    plt.figure(figsize=(12, 8))
    
    # สร้าง scatter plot
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], 
                         c=y, cmap='tab10', s=100, alpha=0.8, edgecolors='black', linewidth=1)
    
    # ตั้งค่ากราฟ
    plt.xlabel("First Principal Component", fontsize=12, fontweight='bold')
    plt.ylabel("Second Principal Component", fontsize=12, fontweight='bold')
    plt.title("ผลของการลดมิติใบหน้าด้วย PCA\n(รูปภาพจริงจาก saved_images)", fontsize=14, fontweight='bold')
    
    # เพิ่ม colorbar
    cbar = plt.colorbar(scatter, label="รูปภาพที่แตกต่างกัน")
    cbar.set_label("รูปภาพที่แตกต่างกัน", fontsize=12)
    
    # เพิ่ม grid
    plt.grid(True, alpha=0.3)
    
    # เพิ่ม legend
    unique_labels = np.unique(y)
    for i, label in enumerate(unique_labels):
        plt.scatter([], [], c=plt.cm.tab10(i), label=target_names[i], s=100)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # ปรับ layout
    plt.tight_layout()
    
    # บันทึกกราฟ
    plt.savefig('pca_real_images_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("บันทึกกราฟเป็น pca_real_images_analysis.png")

def show_original_images(original_images, target_names):
    """
    แสดงรูปภาพต้นฉบับ
    
    Args:
        original_images: รูปภาพต้นฉบับ
        target_names: ชื่อรูปภาพ
    """
    print("\n=== รูปภาพต้นฉบับ ===")
    
    n_images = len(original_images)
    fig, axes = plt.subplots(1, n_images, figsize=(15, 5))
    
    if n_images == 1:
        axes = [axes]
    
    for i, (img, name) in enumerate(zip(original_images, target_names)):
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f"{name}", fontsize=12, fontweight='bold')
        axes[i].axis('off')
    
    plt.suptitle("รูปภาพต้นฉบับจาก saved_images", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('original_images.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("บันทึกรูปภาพต้นฉบับเป็น original_images.png")

def show_pca_components(pca, n_components=4):
    """
    แสดง PCA components (Eigenfaces)
    
    Args:
        pca: object PCA
        n_components: จำนวน components ที่จะแสดง
    """
    print("\n=== PCA Components (Eigenfaces) ===")
    
    # ตรวจสอบจำนวน components ที่มีจริง
    actual_components = pca.components_.shape[0]
    display_components = min(n_components, actual_components)
    
    print(f"แสดง {display_components} components จาก {actual_components} components ที่มี")
    
    # สร้าง subplot
    if display_components == 1:
        fig, axes = plt.subplots(1, 1, figsize=(6, 6))
        axes = [axes]
    elif display_components == 2:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    else:
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        axes = axes.ravel()
    
    for i in range(display_components):
        # แปลง component กลับเป็นรูปภาพ
        component = pca.components_[i].reshape(62, 47)
        axes[i].imshow(component, cmap='gray')
        axes[i].set_title(f'PCA Component {i+1}', fontsize=12, fontweight='bold')
        axes[i].axis('off')
    
    # ซ่อน subplot ที่ไม่ใช้
    if display_components < 4 and len(axes) > display_components:
        for i in range(display_components, len(axes)):
            axes[i].set_visible(False)
    
    plt.suptitle("PCA Components (Eigenfaces)", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('pca_components_real.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("บันทึก PCA components เป็น pca_components_real.png")

def analyze_image_similarity(X_pca, target_names):
    """
    วิเคราะห์ความใกล้เคียงระหว่างรูปภาพ
    
    Args:
        X_pca: ข้อมูลหลังลดมิติ
        target_names: ชื่อรูปภาพ
    """
    print("\n=== การวิเคราะห์ความใกล้เคียงระหว่างรูปภาพ ===")
    
    # คำนวณระยะทางระหว่างรูปภาพ
    from sklearn.metrics.pairwise import euclidean_distances
    
    distances = euclidean_distances(X_pca)
    
    print("ระยะทางระหว่างรูปภาพ:")
    for i in range(len(target_names)):
        for j in range(i+1, len(target_names)):
            dist = distances[i, j]
            print(f"  {target_names[i]} <-> {target_names[j]}: {dist:.3f}")
    
    # หารูปภาพที่ใกล้เคียงที่สุด
    min_dist = float('inf')
    closest_pair = None
    
    for i in range(len(target_names)):
        for j in range(i+1, len(target_names)):
            if distances[i, j] < min_dist:
                min_dist = distances[i, j]
                closest_pair = (i, j)
    
    if closest_pair:
        print(f"\nรูปภาพที่ใกล้เคียงที่สุด:")
        print(f"  {target_names[closest_pair[0]]} <-> {target_names[closest_pair[1]]}")
        print(f"  ระยะทาง: {min_dist:.3f}")

def main():
    """ฟังก์ชันหลัก"""
    print("=" * 70)
    print("Workshop: ลดมิติใบหน้าด้วย PCA และวิเคราะห์ความใกล้เคียง")
    print("ใช้รูปภาพจริงจากโฟลเดอร์ saved_images")
    print("=" * 70)
    
    # 1. โหลดรูปภาพจริง
    X, y, target_names, original_images = load_real_images('saved_images')
    if X is None:
        print("ไม่สามารถโหลดรูปภาพได้")
        return
    
    # 2. แสดงรูปภาพต้นฉบับ
    show_original_images(original_images, target_names)
    
    # 3. เตรียมข้อมูล
    X_scaled, scaler = preprocess_data(X)
    
    # 4. ใช้ PCA
    X_pca, pca = apply_pca(X_scaled, n_components=2)
    
    # 5. แสดงผล
    visualize_pca_results(X_pca, y, target_names)
    
    # 6. แสดง PCA components
    show_pca_components(pca, n_components=4)
    
    # 7. วิเคราะห์ความใกล้เคียง
    analyze_image_similarity(X_pca, target_names)
    
    print("\n" + "=" * 70)
    print("การวิเคราะห์เสร็จสิ้น!")
    print("ไฟล์ที่สร้าง:")
    print("- original_images.png: รูปภาพต้นฉบับ")
    print("- pca_real_images_analysis.png: กราฟแสดงผล PCA")
    print("- pca_components_real.png: PCA Components (Eigenfaces)")
    print("=" * 70)

if __name__ == "__main__":
    main()
