# 🤖 Telegram RAG App

Минималистичный RAG-бот для вопросов и ответов по контенту Telegram-каналов. Использует GigaChat для генерации ответов на основе скачанных постов.

## 🚀 Возможности

- **Сбор постов** из Telegram-каналов
- **Семантический поиск** по контенту
- **Умные ответы** на основе извлеченной информации
- **Локальное хранение** эмбеддингов в FAISS

## 🛠 Технологии

- `Telethon` - работа с Telegram API
- `GigaChat` - языковая модель
- `FAISS` - векторное хранилище
- `LangChain` - оркестрация RAG-пайплайна
- `sentence-transformers` - мультиязычные эмбеддинги

## ⚡ Быстрый старт

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 2. Настройка окружения (создайте файл .env)
```bash
API_ID=your_telegram_api_id
API_HASH=your_telegram_api_hash
GIGACHAT_API_KEY=your_gigachat_api_key
```
### 3. Запуск приложения
```bash
python main.py
```

## ⚙️ Конфигурация
В коде можно изменить:
```python
CHANNEL_LINK = "t.me/your_channel"  # Целевой канал
DOWNLOAD_LIMIT = 30                  # Количество постов
```