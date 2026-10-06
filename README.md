# pr1

Программа скачивает репозиторий с GitHub (или берёт локальный файл / `.zip`),
отбирает код и документацию, прячет секреты, режет файлы на куски (чанки)
и строит короткую карту репозитория.

## Структура

```
main.py            точка входа: python main.py <ссылка-или-файл>
app/
  settings.py      лимиты и адрес базы; можно менять через .env
  scanner.py       скачивание, распаковка, фильтры, скрытие секретов
  chunking.py      нарезка на чанки и карта репозитория
  db/              таблицы PostgreSQL и чтение только своих данных
migrations/        миграции базы (Alembic)
docker-compose.yml локальная база PostgreSQL 16 с pgvector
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
python -m app.worker
```

`python -m app.worker` забирает задачи из базы и индексирует их. Остановить: Ctrl+C. Ключ эмбеддингов — `EMBEDDING_API_KEY` в `.env`. Ключ ответа — `LLM_API_KEY` в `.env`; модель по умолчанию `gpt-4o-mini`.

Оценка качества на фиксированном наборе: `python -m app.eval run`. Порог фильтра доказательств: `python -m app.eval calibrate`.

API и страницы: `python -m app.api`, затем открыть тот же адрес в браузере. Вход через GitHub OAuth (`GITHUB_OAUTH_CLIENT_ID`, `GITHUB_OAUTH_CLIENT_SECRET`). Подпись cookie — `SESSION_SECRET`. На локальном `http://` нужна `SESSION_HTTPS_ONLY=false`, иначе браузер не сохранит Secure cookie.

## База

Для тестов базы и следующих задач нужен PostgreSQL. В Docker:

```powershell
docker compose up -d
```

Снаружи контейнер доступен на порту 5433: порт 5432 обычно занимает установленный PostgreSQL. Пользователь, пароль и база для локальной разработки: `pr1`. Свой адрес можно записать в `.env` как `DATABASE_URL`.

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
