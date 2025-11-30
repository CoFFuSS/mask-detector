import cv2
import os
import argparse
from pathlib import Path


def extract_faces(input_dir, output_dir, min_size=(50, 50)):
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    os.makedirs(output_dir, exist_ok=True)
    
    image_extensions = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')
    
    total_images = 0
    total_faces = 0
    skipped_images = 0
    
    print(f"Обработка изображений из: {input_dir}")
    print(f"Сохранение лиц в: {output_dir}")
    print("-" * 50)
    
    for filename in os.listdir(input_dir):
        if not filename.lower().endswith(image_extensions):
            continue
        
        img_path = os.path.join(input_dir, filename)
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"⚠ Не удалось загрузить: {filename}")
            skipped_images += 1
            continue
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=min_size
        )
        
        total_images += 1
        
        if len(faces) == 0:
            print(f"❌ Лица не найдены: {filename}")
            skipped_images += 1
            continue
        
        base_name = Path(filename).stem
        for i, (x, y, w, h) in enumerate(faces):
            padding = 10
            x_start = max(0, x - padding)
            y_start = max(0, y - padding)
            x_end = min(img.shape[1], x + w + padding)
            y_end = min(img.shape[0], y + h + padding)
            
            face = img[y_start:y_end, x_start:x_end]
            
            if len(faces) == 1:
                output_filename = f"{base_name}.jpg"
            else:
                output_filename = f"{base_name}_face_{i+1}.jpg"
            
            output_path = os.path.join(output_dir, output_filename)
            cv2.imwrite(output_path, face)
            total_faces += 1
        
        print(f"✅ {filename}: найдено {len(faces)} лиц(а)")
    
    print("-" * 50)
    print(f"Обработано изображений: {total_images}")
    print(f"Найдено лиц: {total_faces}")
    print(f"Пропущено изображений: {skipped_images}")
    print(f"Среднее лиц на изображение: {total_faces/total_images if total_images > 0 else 0:.2f}")


def main():
    parser = argparse.ArgumentParser(
        description='Извлечение лиц из изображений для подготовки датасета'
    )
    parser.add_argument(
        'input_dir',
        type=str,
        help='Папка с исходными изображениями'
    )
    parser.add_argument(
        'output_dir',
        type=str,
        help='Папка для сохранения обрезанных лиц'
    )
    parser.add_argument(
        '--min-size',
        type=int,
        nargs=2,
        default=[50, 50],
        metavar=('WIDTH', 'HEIGHT'),
        help='Минимальный размер лица (по умолчанию: 50 50)'
    )
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_dir):
        print(f"❌ Ошибка: Папка '{args.input_dir}' не существует!")
        return
    
    extract_faces(
        args.input_dir,
        args.output_dir,
        min_size=tuple(args.min_size)
    )


if __name__ == "__main__":
    main()
