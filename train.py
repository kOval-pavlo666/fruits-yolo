"""
YOLO Fine-tuning Script
Простий скрипт для донавчання YOLOv8
"""

from ultralytics import YOLO

# Завантажити модель (автоматично завантажиться з інтернету)
model = YOLO('yolov8n.pt')

# Три рядки - і готово! Донавчаємо на своїх даних
results = model.train(
    data='data/dataset.yaml',  # Шлях до вашого датасету
    epochs=100,                 # Кількість епох
    imgsz=640,                 # Розмір зображення
    device=0,                  # GPU id або -1 для CPU
    batch=16,                  # Batch size
    patience=20,               # Early stopping
)

print("✨ Готово!")
