import json

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


# Загрузка и подготовка данных
class SupportDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long),
        }


# Загрузка данных
def load_data(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    texts = [item["text"] for item in data]

    # Преобразуем метки в числа
    label_to_id = {"вопрос": 0, "запрос": 1, "жалоба": 2}
    labels = [label_to_id[item["label"]] for item in data]

    return texts, labels, label_to_id


# Метрики
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted"
    )
    acc = accuracy_score(labels, predictions)

    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}


def main():
    # Загрузка токенизатора и модели
    model_name = "cointegrated/rubert-tiny2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,  # 3 категории: вопрос, запрос, жалоба
    )

    # Загрузка данных
    texts, labels, label_to_id = load_data("./train_data/training_data.json")

    # Разделение на train/val (80/20)
    split_idx = int(0.8 * len(texts))
    train_texts, val_texts = texts[:split_idx], texts[split_idx:]
    train_labels, val_labels = labels[:split_idx], labels[split_idx:]

    # Создание датасетов
    train_dataset = SupportDataset(train_texts, train_labels, tokenizer)
    val_dataset = SupportDataset(val_texts, val_labels, tokenizer)

    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Аргументы обучения
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        logging_steps=50,
        save_steps=100,
        warmup_steps=50,
        weight_decay=0.01,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Обучение
    trainer.train()

    # Сохранение модели
    model.save_pretrained("./fine_tuned_classifier")
    tokenizer.save_pretrained("./fine_tuned_classifier")

    # Сохранение маппинга меток
    id_to_label = {v: k for k, v in label_to_id.items()}
    with open("./fine_tuned_classifier/label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(id_to_label, f, ensure_ascii=False, indent=2)

    print("Модель успешно обучена и сохранена в ./fine_tuned_classifier")


if __name__ == "__main__":
    main()
