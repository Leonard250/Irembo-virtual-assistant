from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from assistant_core import convo_call

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

convo_history = []

@app.post("/chat")
async def chat(payload: dict):
    global convo_history

    user_text = payload.get("message")

    convo_history.append({
        "role": "user",
        "content": user_text
    })

    action = convo_call(convo_history)

    response = action.get("message", "")

    convo_history.append({
        "role": "assistant",
        "content": response
    })

    return {"response": response}   
    