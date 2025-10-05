import asyncio
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from dotenv import load_dotenv
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_gigachat.chat_models import GigaChat
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from telethon import TelegramClient


load_dotenv()

API_ID = os.getenv("API_ID")
API_HASH = os.getenv("API_HASH")
GIGACHAT_API_KEY = os.getenv("GIGACHAT_API_KEY")
CHANNEL_LINK = "t.me/it1one2two"  # или ID канала
DOWNLOAD_LIMIT = 30


@asynccontextmanager
async def telegram_client() -> AsyncGenerator[TelegramClient, None]:
    """Контекстный менеджер для работы с Telegram клиентом"""
    client = TelegramClient("telegram-crawler", API_ID, API_HASH)
    try:
        await client.start()
        yield client
    finally:
        await client.disconnect()


def _create_document(message) -> Document | None:
    document = None
    try:
        document = Document(
            page_content=message.text,
            metadata={
                "source": CHANNEL_LINK,
                "date": message.date,
                "post_id": message.id,
            },
        )
    except ValueError:
        print(
            f"Ошибка при обработке поста / сообщения с id={message.id} от {message.date}",
            end="\n\n",
        )
    return document


async def collect_tg_posts() -> list[Document]:
    documents = []
    messages = []
    async with telegram_client() as client:
        try:
            channel = await client.get_entity(CHANNEL_LINK)
            messages = await client.get_messages(channel, limit=DOWNLOAD_LIMIT)
        except ValueError as ex:
            print(
                f"Ошибка при скачивании постов с тг канала {CHANNEL_LINK}: {ex}",
                end="\n\n",
            )

        for message in messages:
            if doc := _create_document(message):
                documents.append(doc)

    return documents


def init_vectorstore(posts: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    split_docs = text_splitter.split_documents(posts)
    model_name = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    encode_kwargs = {"normalize_embeddings": False}
    embedding = HuggingFaceEmbeddings(
        model_name=model_name, encode_kwargs=encode_kwargs
    )
    return FAISS.from_documents(split_docs, embedding=embedding)


def init_large_language_model(vector_store):
    llm = GigaChat(
        credentials=GIGACHAT_API_KEY,
        model="GigaChat:latest",
        verify_ssl_certs=False,
        profanity_check=False,
    )

    prompt = ChatPromptTemplate.from_template("""Ответь на вопрос пользователя. \
        Используй при этом только информацию из контекста. Если в контексте нет \
        информации для ответа, сообщи об этом пользователю.
        Контекст: {context}
        Вопрос: {input}
        Ответ:""")

    embedding_retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    document_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
    return create_retrieval_chain(embedding_retriever, document_chain)


def start_ask_answer_cycle(llm):
    while True:
        user_query = input("Вопрос: ")
        if user_query == "пока":
            break
        response = llm.invoke({"input": user_query})
        print(response["answer"])


async def main():
    posts = await collect_tg_posts()
    print("Загружено постов:", len(posts))
    if not posts:
        raise SystemExit("Не удалось скачать посты с тг")
    vector_store = init_vectorstore(posts)
    llm = init_large_language_model(vector_store)
    start_ask_answer_cycle(llm)


if __name__ == "__main__":
    asyncio.run(main())
