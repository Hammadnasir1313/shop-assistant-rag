
import math
import os
from dotenv import load_dotenv
from openai import OpenAI

with open("shop_info.txt") as f:
    shop_info = f.read()
chunks =shop_info.strip().split("\n")
#---------------------------------------
def search(question, chunks):
    words = question.lower().split()
    best_chunk = ""
    best_score = 0
    for chunk in chunks:
        score = 0
        for word in words:
            if len(word) > 3 and word in chunk.lower():
                score += 1
        if score > best_score:
            best_score = score
            best_chunk = chunk
    return best_chunk
#---------------------------------------
load_dotenv()

client = OpenAI(
    api_key=os.environ["GEMINI_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

def get_embedding(text):
    response = client.embeddings.create(model="gemini-embedding-001", input=text)
    return response.data[0].embedding

def similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    size_a = math.sqrt(sum(x * x for x in a))
    size_b = math.sqrt(sum(y * y for y in b))
    return dot / (size_a * size_b)

print("Preparing the shop information...")
chunk_embeddings = []
for chunk in chunks:
    chunk_embeddings.append(get_embedding(chunk))
print("Ready!")

def search_by_meaning(question):
    question_embedding = get_embedding(question)
    best_chunk = ""
    best_score = 0
    for i in range(len(chunks)):
        score = similarity(question_embedding, chunk_embeddings[i])
        if score > best_score:
            best_score = score
            best_chunk = chunks[i]
    return best_chunk

messages = [
    {"role": "system", "content": """You are a helpful assistant for a shop in Pakistan.
Answer ONLY using the information given with each question.
Customers may use Urdu or local words (for example "chini" means sugar, "chawal" means rice).
If the answer is not in the information, say: "Sorry, I don't have that information." """},
]

while True:
        question = input("Ask me anything:")
        if question.strip().lower() in ["exit", "exit;", "quit", "bye"]:
            break
        found = search_by_meaning(question)
        messages.append({"role": "user", "content": f"Information: {found}\n\nQuestion: {question}"})
        print("  [found:", found, "]")
        response = client.chat.completions.create(
            model="gemini-flash-lite-latest",
            messages=messages,
        )
        
        reply =  response.choices[0].message.content
        print("AI:", reply)
        messages.append({"role": "assistant", "content": reply})
            