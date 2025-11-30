import os
import shutil
from download_dataset import DatasetDownloader


def reorganize_existing_dataset(dataset_dir='dataset'):
    with_mask_dir = os.path.join(dataset_dir, 'with_mask')
    without_mask_dir = os.path.join(dataset_dir, 'without_mask')
    
    if not os.path.exists(with_mask_dir):
        print(f"❌ Папка {with_mask_dir} не существует!")
        return
    
    os.makedirs(without_mask_dir, exist_ok=True)
    
    image_extensions = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')
    
    print("=" * 60)
    print("ПЕРЕОРГАНИЗАЦИЯ ДАТАСЕТА")
    print("=" * 60)
    print(f"\nПроверка изображений в: {with_mask_dir}")
    print("Логика: если в имени файла НЕТ 'with_mask' или 'with-mask' → переместить в without_mask")
    print("-" * 60)
    
    moved_to_without = 0
    kept_in_with = 0
    
    all_files = [f for f in os.listdir(with_mask_dir) 
                 if f.lower().endswith(image_extensions)]
    
    print(f"Найдено изображений для проверки: {len(all_files)}")
    print("Обработка...\n")
    
    for filename in all_files:
        file_path = os.path.join(with_mask_dir, filename)
        
        filename_lower = filename.lower()
        
        has_with_mask = ('with_mask' in filename_lower or 
                        'with-mask' in filename_lower or 
                        'withmask' in filename_lower)
        
        if not has_with_mask:
            dest_path = os.path.join(without_mask_dir, filename)
            
            counter = 1
            base_name, ext = os.path.splitext(filename)
            while os.path.exists(dest_path):
                dest_path = os.path.join(without_mask_dir, f"{base_name}_{counter}{ext}")
                counter += 1
            
            shutil.move(file_path, dest_path)
            moved_to_without += 1
            if moved_to_without <= 10:
                print(f"  ➡️  Перемещено: {filename}")
            elif moved_to_without == 11:
                print("  ... (продолжается обработка)")
        else:
            kept_in_with += 1
    
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ ПЕРЕОРГАНИЗАЦИИ")
    print("=" * 60)
    print(f"Оставлено в with_mask:    {kept_in_with}")
    print(f"Перемещено в without_mask: {moved_to_without}")
    print("=" * 60)
    
    downloader = DatasetDownloader(dataset_dir)
    downloader.get_statistics()


def manual_reorganize(dataset_dir='dataset', source_dir=None):
    if source_dir is None:
        source_dir = os.path.join(dataset_dir, 'with_mask')
    
    downloader = DatasetDownloader(dataset_dir)
    dataset_structure = downloader._detect_dataset_structure(source_dir)
    
    print(f"Организация датасета из: {source_dir}")
    moved_count = downloader.organize_dataset(source_dir)
    
    return moved_count


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Переорганизация датасета для правильного распределения изображений'
    )
    parser.add_argument(
        '--dataset-dir',
        type=str,
        default='dataset',
        help='Папка с датасетом (по умолчанию: dataset)'
    )
    parser.add_argument(
        '--source-dir',
        type=str,
        default=None,
        help='Папка источник для организации (по умолчанию: переорганизация существующего)'
    )
    
    args = parser.parse_args()
    
    if args.source_dir:
        manual_reorganize(args.dataset_dir, args.source_dir)
    else:
        reorganize_existing_dataset(args.dataset_dir)


if __name__ == "__main__":
    main()
