# pr1

Программа скачивает репозиторий с GitHub (или берёт локальный файл / `.zip`),
отбирает код и документацию, прячет секреты, режет файлы на куски (чанки)
и строит короткую карту репозитория.

## Структура

```
docs/              требования, план и описание устройства, всё в одной папке
app/
  settings.py      лимиты и адрес базы
  db.py            таблицы
  providers.py     две модели: числа для поиска и текст ответа
  prepare.py       скачать репозиторий, нарезать куски, записать их в базу
  ask.py           два поиска и ответ
  web.py           страницы
  eval.py          проверка качества
  templates/       страницы HTML
  static/          стиль и скрипт страницы
eval/              вопросы и маленькие репозитории для проверки
tests/             автоматические проверки
migrations/        обновление таблиц. Настройки в alembic.ini
docker-compose.yml локальная база PostgreSQL
main.py            разовый просмотр репозитория без базы и без сайта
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
python -m app.prepare
```

`python -m app.prepare` забирает задачи из базы и индексирует их. Остановить: Ctrl+C. Ключ эмбеддингов — `EMBEDDING_API_KEY` в `.env`. Ключ ответа — `LLM_API_KEY` в `.env`; модель по умолчанию `gpt-4o-mini`.

Оценка качества на фиксированном наборе: `python -m app.eval run`. Порог фильтра доказательств: `python -m app.eval calibrate`.

API и страницы: `python -m app.web`, затем открыть тот же адрес в браузере. Вход через GitHub OAuth (`GITHUB_OAUTH_CLIENT_ID`, `GITHUB_OAUTH_CLIENT_SECRET`). Подпись cookie — `SESSION_SECRET`. На локальном `http://` нужна `SESSION_HTTPS_ONLY=false`, иначе браузер не сохранит Secure cookie.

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
