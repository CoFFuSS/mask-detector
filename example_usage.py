from mask_detector import MaskDetector
import os


def example_image_detection():
    print("=" * 50)
    print("Пример: Детекция масок на изображении")
    print("=" * 50)
    
    detector = MaskDetector(model_path='mask_detector_model.h5')
    
    image_path = 'test_image.jpg'
    
    if not os.path.exists(image_path):
        print(f"Изображение {image_path} не найдено!")
        print("Поместите тестовое изображение в корень проекта")
        return
    
    print(f"\nОбработка изображения: {image_path}")
    image, results = detector.detect_masks_in_image(
        image_path, 
        output_path='result.jpg'
    )
    
    print(f"\nНайдено лиц: {len(results)}")
    for i, result in enumerate(results, 1):
        status = "С маской" if result['has_mask'] else "Без маски"
        confidence = result['confidence']
        print(f"Лицо {i}: {status} (уверенность: {confidence:.2%})")
    
    print(f"\nРезультат сохранен в result.jpg")


def example_camera_detection():
    print("=" * 50)
    print("Пример: Детекция масок с веб-камеры")
    print("=" * 50)
    
    detector = MaskDetector(model_path='mask_detector_model.h5')
    
    print("\nЗапуск веб-камеры...")
    print("Нажмите 'q' для выхода")
    
    try:
        detector.detect_mask_from_camera()
    except ValueError as e:
        print(f"Ошибка: {e}")
    except KeyboardInterrupt:
        print("\nОстановлено пользователем")


def example_batch_processing():
    print("=" * 50)
    print("Пример: Пакетная обработка изображений")
    print("=" * 50)
    
    detector = MaskDetector(model_path='mask_detector_model.h5')
    
    images_dir = 'test_images'
    
    if not os.path.exists(images_dir):
        print(f"Папка {images_dir} не найдена!")
        print("Создайте папку 'test_images' и поместите туда изображения")
        return
    
    image_files = [
        f for f in os.listdir(images_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]
    
    if not image_files:
        print(f"В папке {images_dir} нет изображений!")
        return
    
    print(f"\nНайдено изображений: {len(image_files)}")
    
    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    
    total_faces = 0
    total_with_mask = 0
    
    for image_file in image_files:
        image_path = os.path.join(images_dir, image_file)
        output_path = os.path.join(output_dir, f'result_{image_file}')
        
        try:
            print(f"\nОбработка: {image_file}")
            image, results = detector.detect_masks_in_image(
                image_path, 
                output_path
            )
            
            total_faces += len(results)
            total_with_mask += sum(1 for r in results if r['has_mask'])
            
            print(f"  Найдено лиц: {len(results)}")
            for i, result in enumerate(results, 1):
                status = "С маской" if result['has_mask'] else "Без маски"
                print(f"    Лицо {i}: {status}")
        
        except Exception as e:
            print(f"  Ошибка при обработке {image_file}: {e}")
    
    print("\n" + "=" * 50)
    print("Итоговая статистика:")
    print(f"Всего обработано изображений: {len(image_files)}")
    print(f"Всего найдено лиц: {total_faces}")
    print(f"Лиц с маской: {total_with_mask}")
    print(f"Лиц без маски: {total_faces - total_with_mask}")
    if total_faces > 0:
        mask_percentage = (total_with_mask / total_faces) * 100
        print(f"Процент лиц с маской: {mask_percentage:.1f}%")
    print("=" * 50)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
        
        if mode == 'camera':
            example_camera_detection()
        elif mode == 'batch':
            example_batch_processing()
        else:
            example_image_detection()
    else:
        print("Доступные режимы:")
        print("  python example_usage.py          # Обработка одного изображения")
        print("  python example_usage.py camera   # Работа с веб-камерой")
        print("  python example_usage.py batch    # Пакетная обработка")
        
        example_image_detection()
