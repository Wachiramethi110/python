import random

secret = random.randint(1, 20)
print("🎲 เกมทายเลข 1–20")

while True:
    guess = int(input("เดาตัวเลข: "))
    if guess == secret:
        print("✅ ถูกต้อง! คุณชนะแล้ว")
        break
    elif guess < secret:
        print("⬆ เลขมากกว่านี้")
    else:
        print("⬇ เลขน้อยกว่านี้")
