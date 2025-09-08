from ast import Name
import pandas as jaykub


data = {
    "Name": ["A", "B", "C", "D", "E"],
    "Score": [65, 80, 55, 90, 72]
}

# แปลง dictionary เป็น DataFrame
dataf = jaykub.DataFrame(data)

print("คะเเนนที่มากที่สุด", dataf["Score"].max())
print("คะเเนนที่น้อยที่สุด", dataf["Score"].min())

print("คะเเนนที่มากกว่า70คะเเนน:")
print(dataf[dataf["Score"] > 70])