# Ferry Chatbot Assistant

An AI-powered **ferry booking assistant** built with Python, Gradio, Sentence Transformers, and FAISS.

The chatbot can understand user queries using **semantic similarity**, handle basic booking and refund workflows, answer ferry policy FAQs, and provide the next available sailing time.

## Features

 Ferry ticket booking
   Refund processing
   Next ferry schedule
   FAQ and policy assistance
   Semantic intent detection
   FAISS similarity search
   Interactive Gradio chat interface
   Travel-date validation
   Ticket-number validation
   Conversation state management

## Technologies

* **Python**
* **Gradio** – Web-based chatbot interface
* **Sentence Transformers** – Semantic text embeddings
* **FAISS** – Fast similarity search
* **NumPy**
* **Regex** – Text normalization and validation

### Model

```text
all-MiniLM-L6-v2
```

The model converts user messages into embeddings, which are compared against predefined intents and FAQ questions using FAISS.

## How It Works

```text
User Message
     ↓
Text Normalization
     ↓
Sentence Transformer
     ↓
Semantic Embedding
     ↓
FAISS Similarity Search
     ↓
Intent / FAQ Detection
     ↓
Business Logic
     ↓
Chatbot Response
```

## Supported Intents

| Intent   | Example                       |
| -------- | ----------------------------- |
| Booking  | "I want to book a ticket"     |
| Refund   | "I want my money back"        |
| Schedule | "When is the next ferry?"     |
| FAQ      | "What is the luggage policy?" |
| Greeting | "Hello"                       |

## Installation

Clone the repository and install the dependencies:

```bash
pip install gradio sentence-transformers faiss-cpu numpy
```

## Run the Chatbot

```bash
python app.py
```

The Gradio interface will start on:

```text
http://localhost:7860
```

## Example Conversation

```text
User: I want to book a ticket

Bot: Sure. Please tell me your full name.

User: John Smith

Bot: Thanks. Please tell me your travel date (YYYY-MM-DD).

User: 2026-09-20

Bot: ✅ Booking confirmed for John Smith on 2026-09-20.
```

Refund example:

```text
User: I want a refund

Bot: Please provide your 8-digit ticket number.

User: 20900001

Bot: Ticket 20900001 is valid. Refund initiated.
```

## Project Structure

```text
ferry-chatbot/
│
├── app.py
├── README.md
└── requirements.txt
```

## Future Improvements

* Connect to a real booking database/API
* Add real-time ferry schedules
* Store user bookings
* Add authentication
* Improve intent recognition
* Deploy the chatbot online
* Add multilingual support


If you find this project useful, consider giving the repository a ⭐.
