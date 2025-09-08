def classify_temperature(temp):
    if temp >= 30:
        return "ร้อน"
    elif temp >= 20:
        return "ปกติ"
    else:
        return "หนาว"

t = float(input("ป้อนอุณหภูมิ (°C): "))
print(f"🌡 อากาศ: {classify_temperature(t)}")
