from transformers import pipeline

model_checkpoint = "AlexBlin/distilbert-tech-classifier"
classifier = pipeline("text-classification", model=model_checkpoint)

class_labels = {
    "LABEL_0": "World (Мировые новости)",
    "LABEL_1": "Sports (Спорт)",
    "LABEL_2": "Business (Бизнес)",
    "LABEL_3": "Sci/Tech (Наука и Технологии)"
}

custom_texts = [
    "NVIDIA announced a new generation of AI chips architecture with liquid cooling subsystems", # Текст про технологии
    "The central bank decided to increase interest rates to fight inflation next quarter",      # Текст про бизнес
    "Real Madrid won the match after an incredible goal in the final minute of extra time",      # Текст про спорт
    "Какой-то текст про банк и деньги лалала bank rates quarter"      
]

print("ТЕСТИРОВАНИЕ")
for text in custom_texts:
    result = classifier(text)[0]
    
    raw_label = result["label"]
    confidence = result["score"] * 100
    readable_label = class_labels.get(raw_label, raw_label)
    
    print(f"\nТекст: \"{text}\"")
    print(f"Класс определенный управляющей системой: {readable_label}")
    print(f"Уверенность модели (Confidence Score): {confidence:.2f}%")