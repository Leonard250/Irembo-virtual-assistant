# Irembo Voice Agent — Web UI

A web interface for the Irembo e-government voice agent.

## Files

| File | Purpose |
|---|---|
| `irembo_ui.html` | Standalone frontend (also served by the Flask server) |
| `irembo_server.py` | Flask backend — wraps your agent and exposes REST + WebSocket API |
| `irembo_agent.py` | Your original agent code (rename your main file to this) |

## Setup

```bash
# 1. Install server dependencies
pip install flask flask-cors flask-socketio

# 2. Rename your agent file
mv your_agent_file.py irembo_agent.py

# 3. Put all three files in the same directory
# 4. Run the server
python irembo_server.py

# 5. Open browser
open http://localhost:5000
```

## Without Flask (UI-only preview)

Just open `irembo_ui.html` directly in your browser.
The UI still works for visual purposes — connect/send buttons will show a 
"cannot reach server" toast until the backend is running.

## UI Features

- **Status Orb** — animated green pulse (listening), amber (processing), blue (browser running)
- **Live Transcript** — all agent speech and your typed commands stream in real time
- **Quick Commands** — one-click chips for common Irembo services
- **Known Facts Panel** — shows every piece of user data the agent has collected
- **Typed Input** — type answers/commands instead of (or alongside) speaking
- **WebSocket + REST fallback** — works reliably even if WebSocket is unavailable

## API Endpoints

| Method | Path | Action |
|---|---|---|
| GET | `/api/state` | Current state snapshot |
| POST | `/api/start` | Start a new agent session |
| POST | `/api/stop` | Stop the current session |
| POST | `/api/pause` | Pause the browser agent |
| POST | `/api/resume` | Resume a paused agent |
| POST | `/api/inject` | Send `{"text":"..."}` into the voice queue |
| POST | `/api/clear` | Clear transcript |

## WebSocket Events

| Direction | Event | Payload |
|---|---|---|
| Server → Client | `state` | Full state object |
| Server → Client | `transcript` | `{role, text, ts}` |
| Server → Client | `clear` | (empty) |
| Client → Server | `inject` | `{text}` |