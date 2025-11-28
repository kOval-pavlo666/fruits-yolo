"""
Простий скрипт для інференції
"""

from ultralytics import YOLO
import cv2

model = YOLO('runs/detect/train/weights/best.pt')

# На одному зображенні
results = model.predict('image.png', conf=0.25, save=True)

# Вивести результати
for result in results:
    print(f"✅ Знайдено об'єктів: {len(result.boxes)}")

    # Для кожного об'єкту вивести інформацію
    for i, box in enumerate(result.boxes):
        cls_name = result.names[int(box.cls)]
        confidence = float(box.conf)
        print(f"   [{i+1}] {cls_name} - впевненість: {confidence:.2%}")

    # Зберегти результат з боксами
    if len(result.boxes) > 0:
        result_image = result.plot()
        cv2.imwrite('prediction_result.jpg', result_image)
        print(f"💾 Результат збережено у 'prediction_result.jpg'")
    else:
        print("❌ Об'єктів не знайдено")

# На папці зображень
# results = model.predict('images/', conf=0.25, save=True)

# На відео
# results = model.predict('video.mp4', conf=0.25, save=True)
