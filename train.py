import os
import numpy as np
import evaluate
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer


HF_TOKEN = os.getenv("HF_TOKEN") 
HF_USERNAME = os.getenv("HF_USERNAME", "AlexBlin") # Здесь можно оставить публичный ник

if not HF_TOKEN:
    raise ValueError("Пожалуйста, установите переменную окружения HF_TOKEN перед запуском скрипта!")

os.environ["HF_TOKEN"] = HF_TOKEN
model_checkpoint = "distilbert-base-uncased"
repo_id = f"{HF_USERNAME}/distilbert-tech-classifier"

print("1. Загрузка датасета...")
raw_datasets = load_dataset("fancyzhx/ag_news")
train_dataset = raw_datasets["train"].shuffle(seed=42).select(range(3000))
test_dataset = raw_datasets["test"].shuffle(seed=42).select(range(500))

print("2. Токенизация...")
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

def preprocess_function(examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)

tokenized_train = train_dataset.map(preprocess_function, batched=True)
tokenized_test = test_dataset.map(preprocess_function, batched=True)

print("3. Настройка метрик...")
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=1)
    acc = accuracy_metric.compute(predictions=preds, references=labels)["accuracy"]
    f1 = f1_metric.compute(predictions=preds, references=labels, average="weighted")["f1"]
    return {"accuracy": acc, "f1_score": f1}

print("4. Инициализация модели и параметров...")
model = AutoModelForSequenceClassification.from_pretrained(model_checkpoint, num_labels=4)

training_args = TrainingArguments(
    output_dir="./bert_results",
    learning_rate=2e-5,               
    per_device_train_batch_size=16,   
    per_device_eval_batch_size=16,
    num_train_epochs=2,               
    weight_decay=0.01,
    eval_strategy="epoch",            
    save_strategy="epoch",
    load_best_model_at_end=True,
    push_to_hub=True,                 
    hub_model_id=repo_id,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    processing_class=tokenizer,       
    compute_metrics=compute_metrics,
)

print("5. Запуск Fine-tuning...")
trainer.train()

print("6. Публикация модели...")
trainer.push_to_hub()
print("Успешно завершено!")