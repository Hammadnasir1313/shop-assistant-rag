# Shop Assistant with RAG

A command-line chatbot that answers customer questions about a shop **only from the shop's own information**, using retrieval-augmented generation (RAG).
It searches by **meaning**, not by exact words, and it understands Urdu and local words such as "chini" (sugar) and "chawal" (rice).

Built with Python and Google Gemini (embeddings + chat), using the OpenAI-compatible API.

## Example

```
Ask me anything: do you accept mobile wallets?
  [found: Payment: cash, JazzCash and Easypaisa. No credit cards. ]
AI: Yes, we accept JazzCash and Easypaisa.

Ask me anything: chawal ki price kia he
  [found: Rice (basmati): Rs. 320 per kg. ]
AI: Rs. 320 per kg.

Ask me anything: do you sell milk?
AI: Sorry, I don't have that information.
```

"Mobile wallets" shares no words with "JazzCash and Easypaisa", but the meaning search still finds the right line.

## How it works

```
shop_info.txt ──split──► chunks ──embed once──► chunk embeddings
                                                      │
question ──embed──► question embedding ──cosine similarity──► best chunk
                                                      │
                    best chunk + question ──► LLM ──► answer
```

1. **Chunking:** the shop information is split into chunks (one line each).
2. **Embeddings:** each chunk is turned into a vector with `gemini-embedding-001` once, at startup.
3. **Retrieval:** each question is embedded, and the chunk with the highest **cosine similarity** is selected.
4. **Generation:** only that chunk is sent to the chat model together with the question. The system prompt tells the model to answer only from the given information and to say when the answer is not available, which prevents made-up answers.
5. **Memory:** the conversation history is kept and sent with every request.

The shop data in `shop_info.txt` is sample data for demonstration.

## Setup

1. Get a free API key from [Google AI Studio](https://aistudio.google.com).
2. Create a `.env` file in this folder:
   ```
   GEMINI_API_KEY=your-key-here
   ```
3. Install the libraries:
   ```
   py -m pip install -r requirements.txt
   ```
4. Run:
   ```
   py main.py
   ```
   Type `exit` to stop.

## What I learned

- How RAG works: retrieval + augmented prompt + generation
- Why keyword search fails ("mobile wallets" found nothing) and how embeddings fix it
- Computing cosine similarity between embedding vectors
- Debugging a RAG app by checking retrieval first, then fixing the prompt (prompt engineering for Urdu words)
