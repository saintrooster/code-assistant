# pr1

Программа скачивает репозиторий с GitHub (или берёт файл документации / `.zip`),
отбирает код и документацию, прячет секреты, режет файлы на куски
и отвечает на вопросы по этому репозиторию.

Сайт — чат. Слева список репозиториев, справа переписка с выбранным.
Следующий вопрос уходит в модель вместе с историей этой переписки.
Кнопка входа через GitHub — сверху справа.

## Структура

```
docs/              требования, план и описание устройства, всё в одной папке
app/
  settings.py      лимиты и адрес базы
  db.py            таблицы
  providers.py     две модели: числа для поиска и текст ответа
  prepare.py       скачать репозиторий, нарезать куски, записать их в базу
  ask.py           два поиска, ответ и история беседы
  site.py          сайт на Streamlit
  web.py           HTTP API
  eval.py          проверка качества
eval/              вопросы и маленькие репозитории для проверки
tests/             автоматические проверки
migrations/        обновление таблиц. Настройки в alembic.ini
docker-compose.yml база, индексация и сайт
Dockerfile         образ сайта и индексации
main.py            разовый просмотр репозитория без базы и без сайта
```

## Установка (один раз)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Запуск через Docker

Поднимает базу, индексацию и сайт:

```powershell
docker compose up -d --build
```

Сайт: [http://localhost:8501](http://localhost:8501).

В приложении GitHub OAuth в список callback нужно добавить `http://localhost:8501/auth/callback`.
Ключи лежат в `.env`: `GITHUB_OAUTH_CLIENT_ID`, `GITHUB_OAUTH_CLIENT_SECRET`,
`EMBEDDING_API_KEY`, `LLM_API_KEY`, `SESSION_SECRET`.

База снаружи контейнера доступна на порту 5433 (порт 5432 обычно занят
локальным PostgreSQL). Пользователь, пароль и база: `pr1`.

Остановить: `docker compose down`.

## Запуск без Docker-сайта

База всё равно нужна (`docker compose up -d postgres`):

```powershell
python main.py https://github.com/pallets/itsdangerous
python main.py docs\01-product.md
python -m app.prepare
streamlit run streamlit_app.py
```

`python -m app.prepare` забирает задачи из базы и индексирует их. Остановить: Ctrl+C.
Модель ответа по умолчанию `gpt-6-luna`.

Оценка качества: `python -m app.eval run`. Порог фильтра доказательств: `python -m app.eval calibrate`.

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
SCAN_MAX_FILE_BYTES=1073741824
SCAN_MAX_FILES=100000
```
