# action_handler.py

import json
import os
from datetime import datetime


def handle_request(user_id, action_data):
    with open("../data/users.json", "r+", encoding="utf-8") as f:
        users = json.load(f)
        if str(user_id) in users:
            # Пример: обновление статуса
            users[str(user_id)]["status"] = action_data.get("status", "active")
            f.seek(0)
            json.dump(users, f, ensure_ascii=False, indent=4)
            f.truncate()
            return "Данные обновлены."
        return "Пользователь не найден."


def handle_complaint(user_id, complaint_text):
    complaint = {
        "user_id": user_id,
        "timestamp": datetime.now().isoformat(),
        "complaint": complaint_text,
    }
    filename = (
        f"../data/complaints/complaint_{user_id}_{int(datetime.now().timestamp())}.json"
    )
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(complaint, f, ensure_ascii=False, indent=4)
    return "Жалоба зарегистрирована."
