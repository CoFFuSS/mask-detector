# Быстрый старт: Автоматическая загрузка датасета

## 🚀 Автоматическая загрузка датасета

Вместо ручного сбора изображений, вы можете автоматически скачать готовые датасеты!

## Способ 1: Использование готовых датасетов (Рекомендуется)

### Вариант A: Загрузка предопределенных датасетов

```bash
python download_dataset.py --source predefined
```

Этот скрипт автоматически загрузит популярные датасеты с GitHub.

### Вариант B: Загрузка с GitHub напрямую

```bash
python download_dataset.py --source github --url https://github.com/prajnasb/observations
```

### Вариант C: Загрузка с Kaggle

1. **Установите Kaggle API**:

   ```bash
   pip install kaggle
   ```

2. **Получите API ключ**:

   - Зайдите на https://www.kaggle.com/
   - Перейдите в Account → API → Create New Token
   - Скачайте файл `kaggle.json`
   - Поместите его в `~/.kaggle/kaggle.json` (Linux/Mac) или `C:\Users\<username>\.kaggle\kaggle.json` (Windows)

3. **Скачайте датасет**:
   ```bash
   python download_dataset.py --source kaggle --kaggle-dataset omkargurav/face-mask-dataset
   ```

## Популярные датасеты для детекции масок

### Kaggle:

1. **Face Mask Detection Dataset** - `omkargurav/face-mask-dataset`
2. **Medical Mask Dataset** - `andrewmvd/face-mask-detection`
3. **Face Mask Detection** - `wobotintelligence/face-mask-detection-dataset`

### GitHub:

1. **Observations Dataset** - `https://github.com/prajnasb/observations`
2. **Face Mask Detection** - различные репозитории с открытыми датасетами

## Способ 2: Использование готовых датасетов вручную

### С Kaggle (через веб-интерфейс):

1. Зайдите на https://www.kaggle.com/
2. Найдите датасет (например, "Face Mask Detection")
3. Нажмите "Download"
4. Распакуйте архив
5. Используйте `download_dataset.py` для организации:
   ```bash
   python download_dataset.py --source github --url <путь_к_распакованному_архиву>
   ```

## Проверка статистики датасета

После загрузки проверьте количество изображений:

```bash
python download_dataset.py --stats
```

Вы увидите:

- Количество изображений с маской
- Количество изображений без маски
- Общее количество
- Предупреждение о дисбалансе классов (если есть)

## Организация датасета

Скрипт автоматически организует загруженные данные в структуру:

```
dataset/
├── with_mask/      # Все изображения с масками
└── without_mask/   # Все изображения без масок
```

## Пример полного процесса

```bash
# 1. Установите зависимости
pip install -r requirements.txt

# 2. Загрузите датасет
python download_dataset.py --source predefined

# 3. Проверьте статистику
python download_dataset.py --stats

# 4. Обучите модель
python train_model.py dataset 20

# 5. Используйте детектор
python mask_detector.py test_image.jpg result.jpg
```

## Примечания

- ⚠️ **Авторские права**: Убедитесь, что используете датасеты с соответствующими лицензиями
- 📊 **Баланс**: После загрузки проверьте баланс классов
- 🔍 **Качество**: Просмотрите несколько изображений, чтобы убедиться в качестве данных
- 🎯 **Размер**: Для хорошей точности рекомендуется минимум 2000 изображений каждого класса

## Решение проблем

### Ошибка при загрузке с Kaggle:

- Убедитесь, что файл `kaggle.json` находится в правильной папке
- Проверьте, что вы приняли правила использования датасета на Kaggle

### Ошибка при загрузке с GitHub:

- Некоторые репозитории могут быть большими - загрузка может занять время
- Проверьте интернет-соединение

### Недостаточно изображений:

- Загрузите несколько датасетов и объедините их
- Скрипт автоматически объединит все изображения в правильные папки
