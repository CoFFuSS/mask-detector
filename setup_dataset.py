import os
import sys
from download_dataset import DatasetDownloader


def print_menu():
    print("\n" + "=" * 60)
    print("🚀 АВТОМАТИЧЕСКАЯ ЗАГРУЗКА ДАТАСЕТА ДЛЯ ДЕТЕКЦИИ МАСОК")
    print("=" * 60)
    print("\nВыберите способ загрузки:")
    print("1. Загрузить предопределенные датасеты (самый простой способ)")
    print("2. Загрузить с GitHub (укажите URL)")
    print("3. Загрузить с Kaggle (требует настройки API)")
    print("4. Показать статистику текущего датасета")
    print("5. Выход")
    print("-" * 60)


def main():
    output_dir = 'dataset'
    
    while True:
        print_menu()
        choice = input("\nВаш выбор (1-5): ").strip()
        
        downloader = DatasetDownloader(output_dir=output_dir)
        
        if choice == '1':
            print("\n📦 Загрузка предопределенных датасетов...")
            downloader.download_predefined_datasets()
            downloader.get_statistics()
            
        elif choice == '2':
            url = input("\nВведите URL репозитория GitHub: ").strip()
            if url:
                print(f"\n📦 Загрузка с GitHub: {url}")
                downloader.download_github_dataset(url)
                downloader.get_statistics()
            else:
                print("❌ URL не указан!")
                
        elif choice == '3':
            print("\n📦 Загрузка с Kaggle")
            print("⚠️  Требуется настройка Kaggle API:")
            print("   1. Установите: pip install kaggle")
            print("   2. Получите API ключ на kaggle.com")
            print("   3. Сохраните в ~/.kaggle/kaggle.json")
            
            dataset_name = input("\nВведите имя датасета (например: omkargurav/face-mask-dataset): ").strip()
            if dataset_name:
                print(f"\n📦 Загрузка датасета: {dataset_name}")
                downloader.download_kaggle_dataset(dataset_name)
                downloader.get_statistics()
            else:
                print("❌ Имя датасета не указано!")
                
        elif choice == '4':
            stats = downloader.get_statistics()
            if stats['total'] == 0:
                print("\n⚠️  Датасет пуст. Загрузите данные сначала.")
            else:
                print("\n✅ Датасет готов к использованию!")
                print(f"\nСледующий шаг: python train_model.py {output_dir} 20")
                
        elif choice == '5':
            print("\n👋 До свидания!")
            break
            
        else:
            print("\n❌ Неверный выбор! Попробуйте снова.")
        
        if choice in ['1', '2', '3']:
            continue_choice = input("\nПродолжить? (y/n): ").strip().lower()
            if continue_choice != 'y':
                break


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Прервано пользователем. До свидания!")
        sys.exit(0)
