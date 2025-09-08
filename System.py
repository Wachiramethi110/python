# ส่วนที่ 2: รับอุณหภูมิและบอกประเภทอากาศ
def classify_temperature(temp):
    if temp >= 30:
        return "ร้อน"
    elif temp >= 20:
        return "ปกติ"
    else:
        return "หนาว"

while True:
    try:
        t = float(input("ป้อนอุณหภูมิ (°C): "))
        weather = classify_temperature(t)
        print(f"🌡 อากาศ: {weather}")
        break
    except ValueError:
        print("⚠ กรุณาป้อนตัวเลขเท่านั้น!")

# ส่วนที่ 3: แนะนำการพกร่มตามประเภทอากาศ
if weather == "ร้อน" or weather == "หนาว":
    print("⛱ ควรพกร่มออกจากบ้าน")
else:
    print("☀ ไม่ต้องพกร่มหรือพกก็ได้")

