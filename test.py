"""
YOLO Testing Script
Скрипт для тестування натренованої моделі на тестовому наборі
"""

from ultralytics import YOLO
from pathlib import Path
import os

# Знайти останню натреновану модель
runs_dir = Path('runs/detect')
if runs_dir.exists():
    # Шукаємо папку з найвищим номером (останній тренування)
    train_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith('train')])
    if train_dirs:
        latest_train = train_dirs[-1]
        model_path = latest_train / 'weights' / 'best.pt'

        if model_path.exists():
            print(f"✅ Знайдена модель: {model_path}")

            # Завантажити модель
            model = YOLO(str(model_path))

            # Тестування на тестовому наборі
            print("\n🔍 Тестування на тестовому наборі...")
            results = model.val(
                data='data/dataset.yaml',
                split='test',
                conf=0.25,
                iou=0.6,
            )

            print("\n📊 Результати тестування:")
            print(f"mAP50: {results.box.map50:.4f}")
            print(f"mAP50-95: {results.box.map:.4f}")
            print(f"Precision: {results.box.p.mean():.4f}")
            print(f"Recall: {results.box.r.mean():.4f}")

            # Детектування на окремих зображеннях
            print("\n🖼️ Тестування на окремих зображеннях...")
            test_images_dir = Path('data/test/images')
            if test_images_dir.exists():
                test_images = list(test_images_dir.glob('*.jpg')) + list(test_images_dir.glob('*.png'))
                print(f"Знайдено {len(test_images)} тестових зображень")

                # Тестуємо перші 5 зображень
                for img_path in test_images[:5]:
                    print(f"\n  Обробляємо: {img_path.name}")
                    results = model.predict(
                        source=str(img_path),
                        conf=0.25,
                        save=True,
                        project='runs/test_predictions',
                        name='results'
                    )

                    # Виводимо інформацію про виявлені об'єкти
                    for result in results:
                        if result.boxes:
                            print(f"    Виявлено {len(result.boxes)} об'єктів:")
                            for box in result.boxes:
                                class_id = int(box.cls[0])
                                conf = float(box.conf[0])
                                class_name = model.names[class_id]
                                print(f"      - {class_name}: {conf:.2%}")
                        else:
                            print(f"    Об'єктів не виявлено")

            print("\n✨ Тестування завершено!")
            print(f"📁 Результати збережені в: runs/test_predictions/results")
        else:
            print(f"❌ Модель не знайдена за шляхом: {model_path}")
            print("Спочатку запустіть тренування: python train.py")
    else:
        print("❌ Папок тренування не знайдено в runs/detect")
        print("Спочатку запустіть тренування: python train.py")
else:
    print("❌ Папка runs/detect не існує")
    print("Спочатку запустіть тренування: python train.py")

