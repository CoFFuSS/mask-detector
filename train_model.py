import os
import numpy as np
import cv2
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


def load_dataset(data_dir):
    X = []
    y = []
    
    img_size = (128, 128)
    
    with_mask_dir = os.path.join(data_dir, 'with_mask')
    if os.path.exists(with_mask_dir):
        for filename in os.listdir(with_mask_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(with_mask_dir, filename)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, img_size)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    X.append(img)
                    y.append(1)
    
    without_mask_dir = os.path.join(data_dir, 'without_mask')
    if os.path.exists(without_mask_dir):
        for filename in os.listdir(without_mask_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(without_mask_dir, filename)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, img_size)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    X.append(img)
                    y.append(0)
    
    X = np.array(X)
    y = np.array(y)
    
    X = X.astype('float32') / 255.0
    
    y = keras.utils.to_categorical(y, 2)
    
    return X, y


def build_model():
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dense(2, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def train_model(data_dir='dataset', epochs=20, batch_size=32):
    print("Загрузка датасета...")
    X, y = load_dataset(data_dir)
    
    if len(X) == 0:
        print("Ошибка: Не найдено изображений в датасете!")
        print("Создайте папки 'with_mask' и 'without_mask' в директории 'dataset'")
        return
    
    print(f"Загружено {len(X)} изображений")
    print(f"С маской: {np.sum(y[:, 1])}, Без маски: {np.sum(y[:, 0])}")
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Обучающая выборка: {len(X_train)}")
    print(f"Валидационная выборка: {len(X_val)}")
    
    print("\nСоздание модели...")
    model = build_model()
    model.summary()
    
    datagen = keras.preprocessing.image.ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2
    )
    
    print("\nНачало обучения...")
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=batch_size),
        steps_per_epoch=len(X_train) // batch_size,
        epochs=epochs,
        validation_data=(X_val, y_val),
        verbose=1
    )
    
    model_path = 'mask_detector_model.h5'
    model.save(model_path)
    print(f"\nМодель сохранена в {model_path}")
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Точность (обучение)')
    plt.plot(history.history['val_accuracy'], label='Точность (валидация)')
    plt.xlabel('Эпоха')
    plt.ylabel('Точность')
    plt.legend()
    plt.title('Точность модели')
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Потери (обучение)')
    plt.plot(history.history['val_loss'], label='Потери (валидация)')
    plt.xlabel('Эпоха')
    plt.ylabel('Потери')
    plt.legend()
    plt.title('Потери модели')
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("Графики обучения сохранены в training_history.png")
    
    print("\nОценка модели на валидационной выборке...")
    loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"Точность: {accuracy:.2%}")
    print(f"Потери: {loss:.4f}")


def main():
    import sys
    
    data_dir = sys.argv[1] if len(sys.argv) > 1 else 'dataset'
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    
    print("=" * 50)
    print("Обучение модели детекции масок")
    print("=" * 50)
    
    train_model(data_dir=data_dir, epochs=epochs)


if __name__ == "__main__":
    main()
