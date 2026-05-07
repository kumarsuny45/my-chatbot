!pip install gradio sentence-transformers faiss-cpu --quiet

import re
import gradio as gr
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from datetime import datetime, timedelta

# -------------------- UTILITY --------------------

def normalize_text(text):
    text = text.lower()
    text = re.sub(r'(.)\1{2,}', r'\1', text)  # remove repeated letters
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.strip()

# -------------------- DATA --------------------

VALID_TICKETS = set(str(20900000 + i) for i in range(50))

# Intent knowledge
knowledge = [
    ("hi", "Hello! How can I help you today?"),
    ("hello", "Hello! How can I help you today?"),
    ("booking", "BOOKING_INTENT"),
    ("book ticket", "BOOKING_INTENT"),
    ("i want to book", "BOOKING_INTENT"),
    ("refund", "REFUND_INTENT"),
    ("money back", "REFUND_INTENT"),
    ("cancel ticket", "REFUND_INTENT"),
    ("policy", "FAQ_INTENT"),
    ("policies", "FAQ_INTENT"),
    ("faq", "FAQ_INTENT"),
    ("rules", "FAQ_INTENT"),
    ("schedule", "SCHEDULE_INTENT"),
    ("ferry time", "SCHEDULE_INTENT"),
    ("next sailing", "SCHEDULE_INTENT"),
    ("time for next sailing", "SCHEDULE_INTENT"),
]

# FAQ data
faq_data = [
    ("check in time",
     "Passengers should arrive 30–45 minutes before departure. Boarding closes 10–15 minutes before sailing."),
    ("refund policy",
     "Refunds depend on cancellation time. Tickets cancelled after departure are usually non-refundable."),
    ("cancellation",
     "Cancellations before the cut-off time may be eligible for partial or full refunds."),
    ("luggage policy",
     "Passengers may carry limited personal luggage free of charge. Extra luggage may incur fees."),
    ("pets policy",
     "Pets are allowed only in designated areas or carriers. Service animals are permitted."),
    ("weather delay",
     "Sailings may be delayed or cancelled due to weather or operational reasons."),
    ("boarding rules",
     "Passengers must follow crew instructions. Disruptive behavior may result in removal without refund."),
]

# -------------------- MODEL & INDEXES --------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

# Intent embeddings
intent_questions = [normalize_text(q) for q, _ in knowledge]
intent_answers = [a for _, a in knowledge]
intent_embeddings = model.encode(intent_questions, normalize_embeddings=True)
intent_index = faiss.IndexFlatIP(intent_embeddings.shape[1])
intent_index.add(intent_embeddings)

# FAQ embeddings
faq_questions = [normalize_text(q) for q, _ in faq_data]
faq_answers = [a for _, a in faq_data]
faq_embeddings = model.encode(faq_questions, normalize_embeddings=True)
faq_index = faiss.IndexFlatIP(faq_embeddings.shape[1])
faq_index.add(faq_embeddings)

# -------------------- STATE --------------------

state = {"intent": None, "name": None, "date": None}

def reset_state():
    global state
    state = {"intent": None, "name": None, "date": None}

# -------------------- BUSINESS LOGIC --------------------

def next_ferries(n=1):
    """
    Returns next n ferry departures.
    Ferries run from 03:00 to 23:55 with 1.5 hour intervals.
    """
    now = datetime.now()
    ferry_start = now.replace(hour=3, minute=0, second=0, microsecond=0)
    ferry_end = now.replace(hour=23, minute=55, second=0, microsecond=0)
    delta = timedelta(hours=1, minutes=30)

    ferry_times = []
    current_time = ferry_start
    while current_time <= ferry_end:
        ferry_times.append(current_time)
        current_time += delta

    upcoming = [ft for ft in ferry_times if ft > now]
    if len(upcoming) < n:
        # Add first ferries of tomorrow
        next_day = ferry_start + timedelta(days=1)
        while len(upcoming) < n:
            upcoming.append(next_day)
            next_day += delta

    return [ft.strftime("%H:%M") for ft in upcoming[:n]]

def faq_search(query):
    vec = model.encode([normalize_text(query)], normalize_embeddings=True)
    scores, indices = faq_index.search(vec, 1)
    if scores[0][0] < 0.4:
        return (
            "I can help with ferry policies like:\n"
            "• Refunds\n• Luggage\n• Check-in time\n• Pets\n• Weather delays\n\n"
            "Please ask a specific policy question."
        )
    return faq_answers[indices[0][0]]

def chatbot_logic(user_input):
    global state
    user_norm = normalize_text(user_input)


    if user_norm in ["exit", "cancel", "main menu", "reset", "start over"]:
        reset_state()
        return "You are back at the main menu. How can I help you?"


    if state["intent"] == "BOOKING":
        if "refund" in user_norm:
            state = {"intent": "REFUND", "name": None, "date": None}
            return "Please provide your 8-digit ticket number."

        if not state["name"]:
            state["name"] = user_input
            return "Thanks. Please tell me your travel date (YYYY-MM-DD)."

        if not state["date"]:
            # Validate date
            try:
                travel_date = datetime.strptime(user_input, "%Y-%m-%d")
                if travel_date.date() < datetime.now().date():
                    return "❌ You cannot book for a past date. Please enter a valid travel date (YYYY-MM-DD)."
                state["date"] = travel_date.strftime("%Y-%m-%d")
                name, date = state["name"], state["date"]
                reset_state()
                return f"✅ Booking confirmed for {name} on {date}."
            except ValueError:
                return "❌ Invalid date format. Please enter in YYYY-MM-DD."


    if state["intent"] == "REFUND":
        if "book" in user_norm:
            state = {"intent": "BOOKING", "name": None, "date": None}
            return "Sure. Please tell me your full name."
        ticket = re.findall(r"\d{8}", user_input)
        if ticket:
            reset_state()
            if ticket[0] in VALID_TICKETS:
                return f"Ticket {ticket[0]} is valid. Refund initiated."
            else:
                return "Invalid ticket number. Please contact support."
        return "Please provide your 8-digit ticket number or type 'cancel'."


    vec = model.encode([user_norm], normalize_embeddings=True)
    scores, indices = intent_index.search(vec, 1)

    if scores[0][0] < 0.4:
        return faq_search(user_input)

    intent = intent_answers[indices[0][0]]

    if intent == "BOOKING_INTENT":
        state = {"intent": "BOOKING", "name": None, "date": None}
        return "Sure. Please tell me your full name."

    if intent == "REFUND_INTENT":
        state = {"intent": "REFUND", "name": None, "date": None}
        return "Please provide your 8-digit ticket number."

    if intent == "FAQ_INTENT":
        return faq_search(user_input)

    if intent == "SCHEDULE_INTENT":
        next_time = next_ferries(1)[0]
        return f"⛴️ The next ferry departs at {next_time}."

    return "How can I help you?"



def chat_interface(message, history):
    response = chatbot_logic(message)
    history.append((message, response))
    return history, history, ""

def clear_chat():
    reset_state()
    return [], ""

with gr.Blocks(title="🚢 Ferry Chatbot") as demo:
    gr.Markdown("## 🚢 Red Funnel Assistant")
    gr.Markdown("Bookings • Refunds • Schedules • Policies (FAQ)")

    chatbot = gr.Chatbot()
    msg = gr.Textbox(placeholder="Type your message here...", show_label=False)
    clear = gr.Button("Clear Chat")

    msg.submit(chat_interface, [msg, chatbot], [chatbot, chatbot, msg])
    clear.click(clear_chat, None, [chatbot, msg])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
