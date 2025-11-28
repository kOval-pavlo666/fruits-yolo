# 🍎 YOLO Fine-tuning для Детекції Фруктів

> Автоматична детекція різних видів фруктів за допомогою сучасної моделі YOLO

---

## 🎯 Про Проект

Комплексне рішення для тренування моделі YOLO на датасеті фруктів.

**Основні можливості:**
- 🚀 Швидке тренування на GPU або CPU
- 📊 Детальне тестування з метриками
- 🖼️ Прогнозування на власних зображеннях

---

## 📦 Вимоги Системи

- Python 3.8+
- 4+ GB ОЗУ (рекомендується 8+ GB)
- 5+ GB місця на диску
- NVIDIA GPU (опціонально)

---

## 🚀 Встановлення

### 1. Підготовка оточення

```bash
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
```

### 2. Встановлення залежностей

```bash
pip install -r requirements.txt
```

### 3. Отримання датасету

Датасет: [Fruit Object Detection Dataset](https://datasetninja.com/fruit-object-detection)

```bash
unzip dataset.zip -d data/
```

---

## 💻 Швидкий Старт

```bash
# Тренування
python train.py

# Тестування
python test.py

# Прогнозування
python predict.py
```

---

## 📁 Структура Проекту

```
yolo-fine-tuning/
├── data/                    # Датасет
│   ├── dataset.yaml
│   ├── train/   {images/, labels/}
│   ├── valid/   {images/, labels/}
│   └── test/    {images/, labels/}
├── train.py                 # Тренування
├── test.py                  # Тестування
├── predict.py               # Прогнозування
├── requirements.txt
└── runs/                    # Результати
```

---
