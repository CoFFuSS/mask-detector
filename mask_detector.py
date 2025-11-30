import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os


class MaskDetector:
    
    def __init__(self, model_path=None):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.model = None
        self.img_size = (128, 128)
        
        if model_path and os.path.exists(model_path):
            self.model = keras.models.load_model(model_path)
            print(f"Модель загружена из {model_path}")
        else:
            print("Модель не найдена. Создайте модель с помощью train_model.py")
    
    def build_model(self):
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
    
    def detect_faces(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        return faces
    
    def preprocess_face(self, image, face_coords):
        x, y, w, h = face_coords
        face_roi = image[y:y+h, x:x+w]
        face_resized = cv2.resize(face_roi, self.img_size)
        face_normalized = face_resized.astype('float32') / 255.0
        face_expanded = np.expand_dims(face_normalized, axis=0)
        return face_expanded
    
    def predict_mask(self, image, face_coords):
        if self.model is None:
            raise ValueError("Модель не загружена. Создайте модель с помощью train_model.py")
        
        face_processed = self.preprocess_face(image, face_coords)
        predictions = self.model.predict(face_processed, verbose=0)
        
        prediction = np.argmax(predictions[0])
        confidence = predictions[0][prediction]
        
        return prediction, confidence
    
    def detect_masks_in_image(self, image_path, output_path=None):
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Не удалось загрузить изображение: {image_path}")
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_copy = image.copy()
        
        faces = self.detect_faces(image)
        
        results = []
        
        for (x, y, w, h) in faces:
            try:
                prediction, confidence = self.predict_mask(image, (x, y, w, h))
                
                label = "С маской" if prediction == 1 else "Без маски"
                color = (0, 255, 0) if prediction == 1 else (0, 0, 255)
                
                cv2.rectangle(image_copy, (x, y), (x+w, y+h), color, 2)
                
                text = f"{label}: {confidence:.2f}"
                cv2.putText(
                    image_copy, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
                )
                
                results.append({
                    'face': (x, y, w, h),
                    'has_mask': prediction == 1,
                    'confidence': float(confidence)
                })
                
            except Exception as e:
                print(f"Ошибка при обработке лица: {e}")
                continue
        
        if output_path:
            cv2.imwrite(output_path, image_copy)
            print(f"Результат сохранен в {output_path}")
        
        return image_copy, results
    
    def detect_mask_from_camera(self):
        if self.model is None:
            raise ValueError("Модель не загружена. Создайте модель с помощью train_model.py")
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            raise ValueError("Не удалось открыть веб-камеру")
        
        print("Нажмите 'q' для выхода")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            faces = self.detect_faces(frame)
            
            for (x, y, w, h) in faces:
                try:
                    prediction, confidence = self.predict_mask(frame, (x, y, w, h))
                    
                    label = "С маской" if prediction == 1 else "Без маски"
                    color = (0, 255, 0) if prediction == 1 else (0, 0, 255)
                    
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    
                    text = f"{label}: {confidence:.2f}"
                    cv2.putText(
                        frame, text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
                    )
                    
                except Exception as e:
                    continue
            
            cv2.imshow('Детектор масок', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()


def main():
    import sys
    
    if len(sys.argv) < 2:
        print("Использование:")
        print("  python mask_detector.py <путь_к_изображению> [путь_для_сохранения]")
        print("  python mask_detector.py camera  # для работы с веб-камерой")
        return
    
    detector = MaskDetector(model_path='mask_detector_model.h5')
    
    if sys.argv[1].lower() == 'camera':
        detector.detect_mask_from_camera()
    else:
        image_path = sys.argv[1]
        output_path = sys.argv[2] if len(sys.argv) > 2 else 'result.jpg'
        
        image, results = detector.detect_masks_in_image(image_path, output_path)
        
        print(f"\nНайдено лиц: {len(results)}")
        for i, result in enumerate(results, 1):
            status = "С маской" if result['has_mask'] else "Без маски"
            print(f"Лицо {i}: {status} (уверенность: {result['confidence']:.2%})")


if __name__ == "__main__":
    main()
