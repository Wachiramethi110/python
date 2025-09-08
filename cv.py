import os
from PIL import Image, ImageFilter, ImageEnhance
import numpy as np

def process_image(image_path):
    """ประมวลผลภาพตามขั้นตอนที่กำหนด"""
    
    # 1. โหลดภาพจากโฟลเดอร์ saved_images
    print(f"กำลังโหลดภาพ: {image_path}")
    try:
        image = Image.open(image_path)
        print(f"✅ โหลดภาพสำเร็จ - ขนาด: {image.size}")
    except Exception as e:
        print(f"ไม่สามารถโหลดภาพ {image_path} ได้: {e}")
        return None
    
    # 2. แปลงภาพเป็น grayscale
    gray = image.convert('L')
    print("✅ แปลงเป็น grayscale เสร็จสิ้น")
    
    # 3. ใช้ GaussianBlur เพื่อลด noise (5,5)
    blurred = gray.filter(ImageFilter.GaussianBlur(radius=2))
    print("✅ ใช้ GaussianBlur เสร็จสิ้น")
    
    # 4. ใช้ Canny edge detection (จำลองด้วย Sobel filter)
    # แปลงเป็น numpy array
    gray_array = np.array(gray)
    blurred_array = np.array(blurred)
    
    # ใช้ Sobel filter เพื่อหา edges
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    
    # คำนวณ gradient
    grad_x = np.abs(np.convolve(blurred_array.flatten(), sobel_x.flatten(), mode='same').reshape(blurred_array.shape))
    grad_y = np.abs(np.convolve(blurred_array.flatten(), sobel_y.flatten(), mode='same').reshape(blurred_array.shape))
    
    # รวม gradient
    edges_array = np.sqrt(grad_x**2 + grad_y**2)
    edges_array = np.clip(edges_array, 0, 255).astype(np.uint8)
    
    # แปลงกลับเป็น PIL Image
    edges = Image.fromarray(edges_array)
    print("✅ ใช้ Edge Detection เสร็จสิ้น")
    
    # 5. จับใบหน้าและรู้ว่าเป็นมนุษย์ (จำลองด้วยการวิเคราะห์สีผิว)
    print("🔍 กำลังวิเคราะห์ใบหน้า...")
    
    # แปลงภาพเป็น RGB สำหรับการวิเคราะห์สี
    rgb_image = image.convert('RGB')
    rgb_array = np.array(rgb_image)
    
    # วิเคราะห์สีผิว (Skin color detection)
    # สีผิวมนุษย์มักอยู่ในช่วง R>95, G>40, B>20 และ R>G, R>B
    skin_pixels = 0
    total_pixels = rgb_array.shape[0] * rgb_array.shape[1]
    
    for i in range(rgb_array.shape[0]):
        for j in range(rgb_array.shape[1]):
            r, g, b = rgb_array[i, j]
            if (r > 95 and g > 40 and b > 20 and 
                r > g and r > b and 
                abs(r - g) > 15):
                skin_pixels += 1
    
    skin_percentage = (skin_pixels / total_pixels) * 100
    
    # กำหนดเกณฑ์การตรวจพบใบหน้า
    face_detected = skin_percentage > 5  # ถ้ามีสีผิวมากกว่า 5% ของภาพ
    
    # สร้างภาพที่แสดงผลการวิเคราะห์
    result_image = image.copy()
    
    if face_detected:
        # วาดกรอบรอบภาพ (จำลองการจับใบหน้า)
        width, height = result_image.size
        border_size = 20
        for i in range(border_size):
            for j in range(width):
                result_image.putpixel((j, i), (255, 0, 0))  # เส้นบน
                result_image.putpixel((j, height-1-i), (255, 0, 0))  # เส้นล่าง
            for j in range(height):
                result_image.putpixel((i, j), (255, 0, 0))  # เส้นซ้าย
                result_image.putpixel((width-1-i, j), (255, 0, 0))  # เส้นขวา
        
        print(f"✅ ตรวจพบใบหน้าของมนุษย์ (สีผิว: {skin_percentage:.1f}%)")
    else:
        print(f"❌ ไม่พบใบหน้าของมนุษย์ (สีผิว: {skin_percentage:.1f}%)")
    
    return image, gray, blurred, edges, result_image, face_detected, skin_percentage

def main():
    print("โปรแกรมประมวลผลภาพด้วย PIL")
    print("=" * 50)
    
    # ตรวจสอบโฟลเดอร์ saved_images
    image_folder = "saved_images"
    if not os.path.exists(image_folder):
        print(f"ไม่พบโฟลเดอร์ {image_folder}")
        return
    
    # หาไฟล์ภาพในโฟลเดอร์
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    
    for file in os.listdir(image_folder):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(os.path.join(image_folder, file))
    
    if not image_files:
        print(f"ไม่พบไฟล์ภาพในโฟลเดอร์ {image_folder}")
        return
    
    print(f"พบไฟล์ภาพ {len(image_files)} ไฟล์:")
    for i, file in enumerate(image_files):
        print(f"{i+1}. {os.path.basename(file)}")
    
    # ประมวลผลภาพแรก
    if image_files:
        result = process_image(image_files[0])
        
        if result is not None:
            image, gray, blurred, edges, result_image, face_detected, skin_percentage = result
            
            # แสดงผลลัพธ์
            print("\n" + "="*50)
            print("ผลลัพธ์การประมวลผล:")
            print("="*50)
            
            # แสดงภาพ
            print("📸 แสดงภาพผลลัพธ์...")
            image.show()
            gray.show()
            blurred.show()
            edges.show()
            result_image.show()
            
            print(f"📊 สถิติการวิเคราะห์:")
            print(f"   - เปอร์เซ็นต์สีผิว: {skin_percentage:.1f}%")
            print(f"   - ตรวจพบใบหน้า: {'ใช่' if face_detected else 'ไม่'}")
            
            if face_detected:
                print("✅ ตรวจพบมนุษย์ในภาพ")
            else:
                print("❌ ไม่พบใบหน้าของมนุษย์")
            
            # บันทึกภาพผลลัพธ์
            print("\n💾 บันทึกภาพผลลัพธ์...")
            gray.save('output_gray.jpg')
            blurred.save('output_blur.jpg')
            edges.save('output_edges.jpg')
            result_image.save('output_faces.jpg')
            print("✅ บันทึกภาพผลลัพธ์เสร็จสิ้น")
            
        else:
            print("เกิดข้อผิดพลาดในการประมวลผลภาพ")

if __name__ == "__main__":
    main()