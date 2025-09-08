import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import numpy as np

# ข้อมูลสำหรับเทรนโมเดล
X = [[150, 0], [170, 0], [160, 1], [180, 1]]  # [ความสูง, เพศ(0=หญิง,1=ชาย)]
y = ["A", "A", "B", "B"]

# สร้าง DataFrame 
dataf = pd.DataFrame(X, columns=["height", "gender"])
dataf["class"] = y
print("ตารางข้อมูล:")
print(dataf, "\n")

# สร้างและเทรนโมเดล Decision Tree
model = DecisionTreeClassifier()
model.fit(X, y)

# ทำนายผลลัพธ์
newdata = [[165, 0]]  # [ความสูง=165, เพศ=หญิง]
prediction = model.predict(newdata)

print(f"ข้อมูลใหม่: {newdata[0]}")
print(f"ผลการทำนาย: คลาส {prediction[0]}")

# สร้างแผนภาพ
plt.figure(figsize=(15, 10))

# 1. แผนภาพกระจาย (Scatter Plot)
plt.subplot(2, 3, 1)
colors = ['red' if c == 'A' else 'blue' for c in y]
plt.scatter([x[0] for x in X], [x[1] for x in X], c=colors, s=100, alpha=0.7)
plt.scatter(newdata[0][0], newdata[0][1], c='green', s=150, marker='*', label='ข้อมูลใหม่')
plt.xlabel('ความสูง (cm)')
plt.ylabel('เพศ (0=หญิง, 1=ชาย)')
plt.title('แผนภาพกระจายข้อมูล')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. แผนภาพแท่งแสดงจำนวนแต่ละคลาส
plt.subplot(2, 3, 2)
class_counts = dataf['class'].value_counts()
plt.bar(class_counts.index, class_counts.values, color=['red', 'blue'], alpha=0.7)
plt.xlabel('คลาส')
plt.ylabel('จำนวน')
plt.title('จำนวนข้อมูลแต่ละคลาส')
plt.grid(True, alpha=0.3)

# 3. แผนภาพแท่งแสดงความสูงเฉลี่ยแต่ละคลาส
plt.subplot(2, 3, 3)
avg_height = dataf.groupby('class')['height'].mean()
plt.bar(avg_height.index, avg_height.values, color=['red', 'blue'], alpha=0.7)
plt.xlabel('คลาส')
plt.ylabel('ความสูงเฉลี่ย (cm)')
plt.title('ความสูงเฉลี่ยแต่ละคลาส')
plt.grid(True, alpha=0.3)

# 4. แผนภาพวงกลมแสดงสัดส่วนเพศ
plt.subplot(2, 3, 4)
gender_counts = dataf['gender'].value_counts()
labels = ['หญิง' if i == 0 else 'ชาย' for i in gender_counts.index]
plt.pie(gender_counts.values, labels=labels, autopct='%1.1f%%', colors=['pink', 'lightblue'])
plt.title('สัดส่วนเพศในข้อมูล')

# 5. แผนภาพแท่งแสดงจำนวนแต่ละเพศและคลาส
plt.subplot(2, 3, 5)
cross_tab = pd.crosstab(dataf['gender'], dataf['class'])
cross_tab.plot(kind='bar', ax=plt.gca(), color=['red', 'blue'], alpha=0.7)
plt.xlabel('เพศ (0=หญิง, 1=ชาย)')
plt.ylabel('จำนวน')
plt.title('จำนวนข้อมูลตามเพศและคลาส')
plt.legend()
plt.grid(True, alpha=0.3)

# 6. แผนภาพแสดงผลการทำนาย
plt.subplot(2, 3, 6)
prediction_color = 'red' if prediction[0] == 'A' else 'blue'
plt.bar(['ผลการทำนาย'], [1], color=prediction_color, alpha=0.7)
plt.ylabel('คลาส')
plt.title(f'ผลการทำนาย: คลาส {prediction[0]}')
plt.ylim(0, 1.2)
plt.text(0, 0.5, f'คลาส {prediction[0]}', ha='center', va='center', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.show()

# แสดงข้อมูลสรุป
print("\n" + "="*50)
print("สรุปการวิเคราะห์:")
print("="*50)
print(f"จำนวนข้อมูลทั้งหมด: {len(dataf)}")
print(f"คลาส A: {len(dataf[dataf['class'] == 'A'])} คน")
print(f"คลาส B: {len(dataf[dataf['class'] == 'B'])} คน")
print(f"หญิง: {len(dataf[dataf['gender'] == 0])} คน")
print(f"ชาย: {len(dataf[dataf['gender'] == 1])} คน")
print(f"ความสูงเฉลี่ยคลาส A: {avg_height['A']:.1f} cm")
print(f"ความสูงเฉลี่ยคลาส B: {avg_height['B']:.1f} cm")
