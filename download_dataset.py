import os
import zipfile
import requests
import shutil
from pathlib import Path
import argparse


class DatasetDownloader:
    
    def __init__(self, output_dir='dataset'):
        self.output_dir = output_dir
        self.with_mask_dir = os.path.join(output_dir, 'with_mask')
        self.without_mask_dir = os.path.join(output_dir, 'without_mask')
        
        os.makedirs(self.with_mask_dir, exist_ok=True)
        os.makedirs(self.without_mask_dir, exist_ok=True)
    
    def download_from_url(self, url, filename=None):
        if filename is None:
            filename = url.split('/')[-1]
        
        print(f"Скачивание: {url}")
        print(f"Сохранение в: {filename}")
        
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            
            with open(filename, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            percent = (downloaded / total_size) * 100
                            print(f"\rПрогресс: {percent:.1f}%", end='', flush=True)
            
            print(f"\n✅ Файл скачан: {filename}")
            return filename
            
        except Exception as e:
            print(f"\n❌ Ошибка при скачивании: {e}")
            if os.path.exists(filename):
                os.remove(filename)
            return None
    
    def extract_zip(self, zip_path, extract_to=None):
        if extract_to is None:
            extract_to = os.path.dirname(zip_path)
        
        print(f"Распаковка: {zip_path}")
        
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
            print(f"✅ Архив распакован в: {extract_to}")
            return True
        except Exception as e:
            print(f"❌ Ошибка при распаковке: {e}")
            return False
    
    def organize_dataset(self, source_dir, pattern='with_mask'):
        print(f"Организация датасета из: {source_dir}")
        
        image_extensions = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')
        moved_count = 0
        with_mask_count = 0
        without_mask_count = 0
        
        print("Логика классификации:")
        print("  - Если в пути/имени есть 'with_mask' или 'with-mask' → with_mask")
        print("  - Иначе → without_mask")
        print("-" * 60)
        
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                if file.lower().endswith(image_extensions):
                    source_path = os.path.join(root, file)
                    
                    dest_dir = self._classify_image(source_path, None)
                    
                    dest_filename = file
                    counter = 1
                    while os.path.exists(os.path.join(dest_dir, dest_filename)):
                        name, ext = os.path.splitext(file)
                        dest_filename = f"{name}_{counter}{ext}"
                        counter += 1
                    
                    dest_path = os.path.join(dest_dir, dest_filename)
                    shutil.move(source_path, dest_path)
                    moved_count += 1
                    
                    if dest_dir == self.with_mask_dir:
                        with_mask_count += 1
                    else:
                        without_mask_count += 1
        
        print(f"✅ Перемещено изображений: {moved_count}")
        print(f"   - С маской: {with_mask_count}")
        print(f"   - Без маски: {without_mask_count}")
        return moved_count
    
    def _detect_dataset_structure(self, source_dir):
        structure = {
            'with_mask_paths': [],
            'without_mask_paths': []
        }
        
        with_mask_keywords = ['with_mask', 'with-mask', 'withmask', 'masked', 'positive']
        without_mask_keywords = ['without_mask', 'without-mask', 'withoutmask', 'no_mask', 'no-mask', 
                                'nomask', 'unmasked', 'negative']
        
        for root, dirs, files in os.walk(source_dir):
            root_lower = root.lower()
            
            current_dir = os.path.basename(root).lower()
            
            if any(keyword in root_lower for keyword in with_mask_keywords):
                if 'without' not in root_lower or 'without_mask' not in root_lower:
                    structure['with_mask_paths'].append(root)
            elif any(keyword in root_lower for keyword in without_mask_keywords):
                structure['without_mask_paths'].append(root)
        
        return structure
    
    def _classify_image(self, image_path, dataset_structure):
        path_lower = image_path.lower()
        filename = os.path.basename(image_path).lower()
        
        with_mask_patterns = ['with_mask', 'with-mask', 'withmask']
        
        for pattern in with_mask_patterns:
            if pattern in path_lower:
                return self.with_mask_dir
        
        for pattern in with_mask_patterns:
            if pattern in filename:
                return self.with_mask_dir
        
        return self.without_mask_dir
    
    def download_kaggle_dataset(self, dataset_name, kaggle_username=None, kaggle_key=None):
        try:
            import kaggle
            from kaggle.api.kaggle_api_extended import KaggleApi
            
            api = KaggleApi()
            if kaggle_username and kaggle_key:
                api.authenticate()
            else:
                api.authenticate()
            
            print(f"Скачивание датасета с Kaggle: {dataset_name}")
            api.dataset_download_files(dataset_name, path='temp_kaggle', unzip=True)
            
            self.organize_dataset('temp_kaggle')
            
            if os.path.exists('temp_kaggle'):
                shutil.rmtree('temp_kaggle')
            
            print("✅ Датасет с Kaggle загружен и организован")
            return True
            
        except ImportError:
            print("❌ Kaggle API не установлен. Установите: pip install kaggle")
            return False
        except Exception as e:
            print(f"❌ Ошибка при загрузке с Kaggle: {e}")
            return False
    
    def download_github_dataset(self, repo_url, file_pattern=None):
        print(f"Скачивание датасета с GitHub: {repo_url}")
        
        if 'github.com' in repo_url:
            if repo_url.endswith('.zip'):
                zip_url = repo_url
            else:
                if repo_url.endswith('/'):
                    repo_url = repo_url[:-1]
                zip_url = f"{repo_url}/archive/refs/heads/main.zip"
                try:
                    response = requests.head(zip_url, timeout=5)
                    if response.status_code != 200:
                        zip_url = f"{repo_url}/archive/refs/heads/master.zip"
                except:
                    zip_url = f"{repo_url}/archive/refs/heads/master.zip"
        
        zip_filename = 'github_dataset.zip'
        zip_path = self.download_from_url(zip_url, zip_filename)
        
        if zip_path:
            temp_dir = 'temp_github'
            if self.extract_zip(zip_path, temp_dir):
                self.organize_dataset(temp_dir)
                
                if os.path.exists(zip_path):
                    os.remove(zip_path)
                if os.path.exists(temp_dir):
                    shutil.rmtree(temp_dir)
                
                print("✅ Датасет с GitHub загружен и организован")
                return True
        
        return False
    
    def download_predefined_datasets(self):
        print("=" * 60)
        print("Загрузка популярных датасетов для детекции масок")
        print("=" * 60)
        
        datasets = [
            {
                'name': 'Face Mask Detection Dataset (GitHub)',
                'url': 'https://github.com/prajnasb/observations/archive/refs/heads/master.zip',
                'type': 'github'
            },
        ]
        
        for dataset in datasets:
            print(f"\n📦 Загрузка: {dataset['name']}")
            if dataset['type'] == 'github':
                self.download_github_dataset(dataset['url'])
            print("-" * 60)
    
    def get_statistics(self):
        with_mask_count = len([
            f for f in os.listdir(self.with_mask_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]) if os.path.exists(self.with_mask_dir) else 0
        
        without_mask_count = len([
            f for f in os.listdir(self.without_mask_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]) if os.path.exists(self.without_mask_dir) else 0
        
        total = with_mask_count + without_mask_count
        
        print("\n" + "=" * 60)
        print("СТАТИСТИКА ДАТАСЕТА")
        print("=" * 60)
        print(f"Изображений с маской:    {with_mask_count}")
        print(f"Изображений без маски:   {without_mask_count}")
        print(f"Всего изображений:       {total}")
        
        if total > 0:
            mask_percent = (with_mask_count / total) * 100
            no_mask_percent = (without_mask_count / total) * 100
            print(f"\nС маской:    {mask_percent:.1f}%")
            print(f"Без маски:   {no_mask_percent:.1f}%")
            
            if abs(mask_percent - 50) > 10:
                print("\n⚠️  ВНИМАНИЕ: Дисбаланс классов! Рекомендуется сбалансировать датасет.")
        
        print("=" * 60)
        
        return {
            'with_mask': with_mask_count,
            'without_mask': without_mask_count,
            'total': total
        }


def main():
    parser = argparse.ArgumentParser(
        description='Автоматическая загрузка датасетов для детекции масок'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='dataset',
        help='Папка для сохранения датасета (по умолчанию: dataset)'
    )
    parser.add_argument(
        '--source',
        type=str,
        choices=['github', 'kaggle', 'predefined'],
        help='Источник датасета: github, kaggle, или predefined'
    )
    parser.add_argument(
        '--url',
        type=str,
        help='URL датасета (для github или прямых ссылок)'
    )
    parser.add_argument(
        '--kaggle-dataset',
        type=str,
        help='Имя датасета Kaggle (например: omkargurav/face-mask-dataset)'
    )
    parser.add_argument(
        '--stats',
        action='store_true',
        help='Показать статистику текущего датасета'
    )
    
    args = parser.parse_args()
    
    downloader = DatasetDownloader(output_dir=args.output)
    
    if args.stats:
        downloader.get_statistics()
        return
    
    if args.source == 'github' and args.url:
        downloader.download_github_dataset(args.url)
    elif args.source == 'kaggle' and args.kaggle_dataset:
        downloader.download_kaggle_dataset(args.kaggle_dataset)
    elif args.source == 'predefined':
        downloader.download_predefined_datasets()
    else:
        print("Использование:")
        print("  python download_dataset.py --source predefined")
        print("  python download_dataset.py --source github --url <URL>")
        print("  python download_dataset.py --source kaggle --kaggle-dataset <dataset_name>")
        print("  python download_dataset.py --stats  # показать статистику")
        print("\nПримеры:")
        print("  python download_dataset.py --source predefined")
        print("  python download_dataset.py --source github --url https://github.com/user/repo")
        return
    
    downloader.get_statistics()


if __name__ == "__main__":
    main()
