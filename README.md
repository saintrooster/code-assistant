# pr1

Программа скачивает репозиторий с GitHub (или берёт локальный файл / `.zip`),
отбирает код и документацию, прячет секреты, режет файлы на куски (чанки)
и строит короткую карту репозитория.

## Структура

```
main.py            точка входа: python main.py <ссылка-или-файл>
app/
  settings.py      лимиты (размеры, количество файлов); можно менять через .env
  scanner.py       скачивание, распаковка, фильтры, скрытие секретов
  chunking.py      нарезка на чанки и карта репозитория
tests/             тесты (pytest)
docs/              архитектура и план разработки
data/              данные
requirements.txt   список библиотек
pytest.ini         настройки pytest
```

## Установка (один раз)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Запуск

```powershell
python main.py https://github.com/pallets/itsdangerous
python main.py docs\01-product.md
```

## Проверки

```powershell
pytest
ruff check
ruff format --check
```

## Настройки в `.env`

Необязательный файл. Каждая настройка пишется на отдельной строке:

```
GITHUB_TOKEN=...
SCAN_MAX_FILE_BYTES=1048576
SCAN_MAX_FILES=5000
```

## Старая версия

Прежняя версия, разбитая на много модулей, сохранена в ветке `full-version`:

```powershell
git checkout full-version   # посмотреть
git checkout main           # вернуться
```
