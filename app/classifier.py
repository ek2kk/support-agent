# classifier.py

import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Глобальные переменные
_model = None
_tokenizer = None
_label_mapping = None


def load_model():
    global _model, _tokenizer, _label_mapping

    if _model is None:
        model_path = "../train/fine_tuned_classifier"
        _model = AutoModelForSequenceClassification.from_pretrained(model_path)
        _tokenizer = AutoTokenizer.from_pretrained(model_path)

        # Загрузка маппинга меток
        with open(f"{model_path}/label_mapping.json", "r", encoding="utf-8") as f:
            _label_mapping = json.load(f)


def classify_message(text):
    load_model()

    # Токенизация
    inputs = _tokenizer(
        text, return_tensors="pt", truncation=True, padding=True, max_length=128
    )

    # Предсказание
    with torch.no_grad():
        outputs = _model(**inputs)
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        predicted_class_id = predictions.argmax().item()

    # Преобразование ID в метку
    return _label_mapping[str(predicted_class_id)]


# Тестирование
if __name__ == "__main__":
    test_messages = [
        "Как я могу сменить пароль?",
        "Пожалуйста, измените мой статус на премиум",
        "У меня проблемы с входом в аккаунт",
    ]

    for msg in test_messages:
        category = classify_message(msg)
        print(f"Сообщение: {msg}")
        print(f"Категория: {category}")
        print()
