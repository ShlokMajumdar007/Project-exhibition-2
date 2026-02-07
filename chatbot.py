import joblib
from preprocess import clean_text
from responses import RESPONSES

# Load trained model
vectorizer = joblib.load("model/vectorizer.pkl")
model = joblib.load("model/classifier.pkl")

print("\n🩺 Gastroenterology Medical Chatbot")
print("Type 'exit' to quit\n")

while True:
    user_input = input("You: ")
    
    if user_input.lower() == "exit":
        print("Chatbot: Take care! 👋")
        break
    
    cleaned = clean_text(user_input)
    vector = vectorizer.transform([cleaned])
    intent = model.predict(vector)[0]
    
    response = RESPONSES.get(intent, RESPONSES["GENERAL"])
    print(f"Chatbot: {response}\n")
