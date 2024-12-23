import json
from aiogram import Bot, Dispatcher, types
from aiogram.filters.command import Command
import asyncio
import aiohttp

# Токен бота
#  t.me/ultrapro14maxtripbot

with open('./configs/config.json', 'r', encoding='utf-8') as f:
        config = json.load(f)
BOT_TOKEN = config['BOT_TOKEN']

bot = Bot(BOT_TOKEN)
dp = Dispatcher()

# URL для запроса
url = "http://0.0.0.0:8000/generate_text"

# Асинхронная функция для выполнения POST-запроса
async def post_request(url, data):
    try:
        async with aiohttp.ClientSession(trust_env=True) as session:
            async with session.post(url, json=data) as response:
                response.raise_for_status()
                return await response.json()
    except aiohttp.ClientError as e:
        return {"text": str(e)}

# Обработчик команды '/start'
@dp.message(Command('start'))
async def start(message: types.Message):
    await message.reply("Добро пожаловать в интерактивный гид!\nВведите место или запрос: ")

@dp.message()
async def answer(message: types.Message):
    data = {"question": message.text}  # Формируем данные для запроса
    # response_json = await post_request(url, data)  # Отправляем запрос и получаем ответ
    received_answer = asyncio.create_task(post_request(url, data))  # Отправляем запрос асинхронно
    response_json = await received_answer
    print(response_json)
    # Проверяем наличие ключей в ответе
    if "answer" in response_json:
        answer_text = response_json["answer"]
    elif "error" in response_json:
        answer_text = f"Error: {response_json['error']}"
    else:
        answer_text = "Sorry, something went wrong."

    await message.reply(answer_text)  # Отправляем полученный ответ

# Основная асинхронная функция для старта бота
async def main():
    await dp.start_polling(bot)

# Запуск бота
if __name__ == "__main__":
    asyncio.run(main())
