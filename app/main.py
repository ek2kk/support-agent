# main.py

from action_handler import handle_complaint, handle_request
from classifier import classify_message
from rag_handler import get_answer, init_qdrant


def process_message(user_id, message):
    category = classify_message(message)
    print(f"[Категория]: {category}")

    if category == "вопрос":
        answer = get_answer(message)
        print(f"[Ответ]: {answer}")
        return answer

    elif category == "запрос":
        # Пример: {"action": "update_status", "status": "premium"}
        action_data = {"status": "premium"}
        result = handle_request(user_id, action_data)
        print(f"[Запрос]: {result}")
        return result

    elif category == "жалоба":
        result = handle_complaint(user_id, message)
        print(f"[Жалоба]: {result}")
        return result


if __name__ == "__main__":
    init_qdrant()
    user_id = str(input("Введите ваш user id: "))
    message = input("Введите сообщение: ")
    process_message(user_id, message)
