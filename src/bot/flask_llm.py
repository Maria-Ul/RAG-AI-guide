from flask import Flask, request, jsonify
# from src.rag.rag_guide import (get_chain, get_retrieval_chain, chat, load_db)
from src.agent.agent import load_guide
app = Flask(__name__)

@app.route('/generate_text', methods=['POST'])
def generate_text():
    try:
        # Получение данных из запроса
        data = request.get_json()
        print(f"Received data: {data}")
        user_question = data.get("question", "")

        if not user_question:
            return jsonify({"error": "Question is required"}), 400

        # Генерация ответа через RAG-агент
        print("Calling chat function with the question...")
        answer = retriever.run(user_question.strip().lower(), "")
        print(f"Generated answer: {answer}")

        # Убедимся, что возвращаем только текст
        if isinstance(answer, str):
            clean_answer = answer.strip('"')  # Убираем лишние кавычки
            return jsonify({"answer": clean_answer})
        else:
            print("Unexpected answer format:", answer)
            return jsonify({"error": "Invalid response format"}), 500

    except Exception as e:
        print(f"Error occurred: {e}")
        return jsonify({"error": "Sorry, something went wrong."}), 500


if __name__ == '__main__':
    # retriever = get_retriever(train_dataset)
    retriever = load_guide()
    print('Retriever initialized')

    # Запуск Flask-приложения
    app.run(host="0.0.0.0", port=8000)
