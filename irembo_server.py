"""
irembo_server.py  —  Irembo Voice Agent  (all-in-one, HTML embedded in Python)
===============================================================================
Setup:
    pip install flask flask-socketio

Run:
    python irembo_server.py

Then open http://localhost:5000 — NO separate HTML file needed.
Your agent must be named irembo_agent.py in the same folder.
"""
import os, sys, time, threading, importlib
from pathlib import Path
from flask import Flask, Response, jsonify, request
from flask_socketio import SocketIO, emit

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "irembo-secret")
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading",
                    logger=False, engineio_logger=False)

_LOCK = threading.Lock()
STATE = {"status":"idle","transcript":[],"browser_status":"","known_facts":{},"is_paused":False}

def update_state(**kw):
    with _LOCK: STATE.update(kw)
    socketio.emit("state", _snap())

def _snap():
    with _LOCK: return dict(STATE)

def push_msg(role, text):
    entry = {"role": role, "text": text, "ts": time.strftime("%H:%M:%S")}
    with _LOCK: STATE["transcript"].append(entry)
    socketio.emit("transcript", entry)
    return entry

_agent = None
_agent_lock = threading.Lock()

def _find_agent_module():
    """Auto-discover agent file — tries known names then scans for main()+speak()."""
    sys.path.insert(0, str(BASE_DIR))
    for name in ["irembo_agent", "main", "agent", "irembo"]:
        if (BASE_DIR / f"{name}.py").exists():
            print(f"[agent] Loading: {BASE_DIR / (name + '.py')}")
            return importlib.import_module(name)
    for pyfile in sorted(BASE_DIR.glob("*.py")):
        if pyfile.name in ("irembo_server.py", "server.py"):
            continue
        try:
            src = pyfile.read_text(encoding="utf-8", errors="ignore")
            if "def main(" in src and "def speak(" in src:
                print(f"[agent] Auto-detected: {pyfile}")
                return importlib.import_module(pyfile.stem)
        except Exception:
            continue
    all_py = [p.name for p in BASE_DIR.glob("*.py")]
    raise FileNotFoundError(
        "No agent file found in " + str(BASE_DIR) + ". Files present: " + str(all_py) + "\nPlease rename your agent script to irembo_agent.py"
    )

def _load():
    global _agent
    with _agent_lock:
        if _agent: return _agent
        mod = _find_agent_module()

        # Patch speak() so agent replies appear in UI
        orig_speak = mod.speak
        def _speak(t):
            push_msg("assistant", t); update_state(status="listening"); orig_speak(t)
        mod.speak = _speak

        # Patch start_thinking if present
        if hasattr(mod, "start_thinking"):
            orig_st = mod.start_thinking
            def _st(): update_state(status="processing"); orig_st()
            mod.start_thinking = _st

        # Patch voice_q so EVERY item placed in it (voice OR typed) shows as user message
        if hasattr(mod, "voice_q"):
            import queue as _queue
            orig_q = mod.voice_q

            class _TrackedQueue(_queue.Queue):
                """Wrapper that emits user messages to the UI whenever text is enqueued."""
                def put(self, item, block=True, timeout=None):
                    # Show in UI only if it looks like a real user utterance
                    if isinstance(item, str) and item.strip() and item not in ("exit","pause","resume"):
                        push_msg("user", item.strip())
                    super().put(item, block=block, timeout=timeout)
                def put_nowait(self, item):
                    if isinstance(item, str) and item.strip() and item not in ("exit","pause","resume"):
                        push_msg("user", item.strip())
                    super().put_nowait(item)

            tracked = _TrackedQueue()
            # Drain anything already in the original queue
            while not orig_q.empty():
                try: tracked.put_nowait(orig_q.get_nowait())
                except Exception: break
            mod.voice_q = tracked

        _agent = mod; return mod

_thread = None

def _run():
    try:
        mod = _load()
        update_state(status="listening",browser_status="",known_facts={},is_paused=False)
        push_msg("system","Session started — listening…")
        mod.main()
    except Exception as exc:
        import traceback; traceback.print_exc()
        update_state(status="error"); push_msg("system",f"Error: {exc}")
    finally:
        update_state(status="idle"); push_msg("system","Session ended.")

UI = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Irembo Voice Agent</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet"/>
<script src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
<script src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
<script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
<script src="https://cdn.socket.io/4.7.5/socket.io.min.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;background:#F1EFE8;font-family:'DM Sans',sans-serif}
#root{height:100%}
@keyframes pulse-ring{0%,100%{transform:scale(1);opacity:.4}50%{transform:scale(2.4);opacity:0}}
@keyframes wave{from{height:15%}to{height:92%}}
@keyframes fadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
.btn{padding:9px 18px;border-radius:9px;border:.5px solid #D3D1C7;background:white;color:#2C2C2A;
  font-size:13px;font-family:'DM Sans',sans-serif;cursor:pointer;font-weight:500;
  display:inline-flex;align-items:center;gap:6px;line-height:1;
  transition:background .14s,border-color .14s,transform .1s}
.btn:hover:not(:disabled){background:#F1EFE8;border-color:#B4B2A9}
.btn:active:not(:disabled){transform:scale(.97)}
.btn:disabled{opacity:.38;cursor:not-allowed}
.btn-g{background:#085041;color:#E1F5EE;border-color:#0F6E56}
.btn-g:hover:not(:disabled){background:#0F6E56}
.btn-r{background:#FCEBEB;color:#A32D2D;border-color:#F7C1C1}
.btn-r:hover:not(:disabled){background:#F7C1C1}
.btn-a{background:#FAEEDA;color:#854F0B;border-color:#FAC775}
.btn-a:hover:not(:disabled){background:#FAC775}
.me{animation:fadeUp .22s ease both}
input[type=text]{font-family:'DM Sans',sans-serif;font-size:14px;border:.5px solid #D3D1C7;
  border-radius:10px;background:white;color:#2C2C2A;outline:none;padding:10px 14px;transition:border-color .15s}
input[type=text]:focus{border-color:#1D9E75;box-shadow:0 0 0 3px rgba(29,158,117,.12)}
input[type=text]:disabled{opacity:.5}
::-webkit-scrollbar{width:4px}::-webkit-scrollbar-thumb{background:#D3D1C7;border-radius:4px}
</style></head><body><div id="root"></div>
<script type="text/babel">
const {useState,useEffect,useRef,useCallback}=React;
const SM={idle:{l:"Idle",c:"#5F5E5A",bg:"#F1EFE8",d:"#888780",p:false},listening:{l:"Listening",c:"#0F6E56",bg:"#E1F5EE",d:"#1D9E75",p:true},processing:{l:"Processing",c:"#185FA5",bg:"#E6F1FB",d:"#378ADD",p:true},browser:{l:"Automating",c:"#854F0B",bg:"#FAEEDA",d:"#EF9F27",p:true},paused:{l:"Paused",c:"#993C1D",bg:"#FAECE7",d:"#D85A30",p:false},done:{l:"Done",c:"#3B6D11",bg:"#EAF3DE",d:"#639922",p:false},error:{l:"Error",c:"#A32D2D",bg:"#FCEBEB",d:"#E24B4A",p:false}};
function Dot({c,p}){return(<span style={{position:"relative",display:"inline-flex",width:9,height:9,flexShrink:0}}>{p&&<span style={{position:"absolute",inset:0,borderRadius:"50%",background:c,animation:"pulse-ring 1.4s ease infinite"}}/>}<span style={{width:9,height:9,borderRadius:"50%",background:c,position:"relative",zIndex:1,display:"block"}}/></span>);}
function Badge({status}){const m=SM[status]||SM.idle;return(<span style={{display:"inline-flex",alignItems:"center",gap:7,padding:"5px 13px",borderRadius:20,background:m.bg,color:m.c,fontSize:11,fontWeight:600,fontFamily:"'DM Mono',monospace",letterSpacing:"0.06em"}}><Dot c={m.d} p={m.p}/>{m.l.toUpperCase()}</span>);}
const BARS=Array.from({length:22},(_,i)=>({delay:`${(i*.055).toFixed(3)}s`,dur:`${(.5+(i%5)*.15).toFixed(2)}s`}));
function Wave({active}){return(<div style={{display:"flex",alignItems:"center",gap:3,height:34,padding:"0 4px"}}>{BARS.map((b,i)=>(<div key={i} style={{width:3,borderRadius:3,background:active?"#1D9E75":"#D3D1C7",minHeight:4,height:active?undefined:"28%",animation:active?`wave ${b.dur} ease-in-out ${b.delay} infinite alternate`:"none"}}/>))}</div>);}
function Msg({role,text,ts}){
  if(role==="system")return(<div style={{textAlign:"center",margin:"8px 0"}}><span style={{fontSize:11,color:"#888780",fontFamily:"'DM Mono',monospace",background:"#F1EFE8",padding:"3px 12px",borderRadius:10}}>{text} · {ts}</span></div>);
  const u=role==="user";
  return(
    <div className="me" style={{display:"flex",flexDirection:"row",gap:10,marginBottom:18,alignItems:"flex-end",paddingLeft:u?"64px":"0",paddingRight:u?"0":"64px"}}>
      <div style={{width:34,height:34,borderRadius:"50%",flexShrink:0,display:"flex",alignItems:"center",justifyContent:"center",fontSize:13,fontWeight:700,background:u?"#16a34a":"#9FE1CB",color:"white",boxShadow:u?"0 2px 8px rgba(22,163,74,0.25)":"none"}}>{u?"🎤":"A"}</div>
      <div style={{flex:1}}>
        <div style={{fontSize:10,color:u?"#16a34a":"#888780",fontFamily:"'DM Mono',monospace",marginBottom:4,fontWeight:600,letterSpacing:"0.05em"}}>{u?"YOU SAID":"AGENT"} · {ts}</div>
        <div style={{background:u?"#f0fdf4":"white",border:u?"1.5px solid #86efac":".5px solid #D3D1C7",borderRadius:u?"4px 16px 16px 16px":"16px 4px 16px 16px",padding:"10px 16px",fontSize:14,lineHeight:1.7,color:u?"#14532d":"#2C2C2A",wordBreak:"break-word",fontWeight:u?500:400,boxShadow:u?"0 2px 12px rgba(22,163,74,0.10)":"none"}}>{text}</div>
      </div>
    </div>
  );
}
function Stat({label,value,color="#085041"}){return(<div style={{textAlign:"center",padding:"8px 4px"}}><div style={{fontSize:22,fontWeight:600,color,lineHeight:1}}>{value}</div><div style={{fontSize:10,color:"#888780",fontFamily:"'DM Mono',monospace",marginTop:3}}>{label}</div></div>);}
function Facts({facts}){const e=Object.entries(facts||{});if(!e.length)return <p style={{fontSize:12,color:"#B4B2A9",textAlign:"center",padding:"14px 0"}}>No data yet</p>;return(<div style={{display:"flex",flexDirection:"column",gap:6}}>{e.map(([k,v])=>(<div key={k} style={{display:"flex",justifyContent:"space-between",gap:8,fontSize:12,padding:"4px 0",borderBottom:".5px solid #F1EFE8"}}><span style={{color:"#888780",textTransform:"capitalize"}}>{k.replace(/_/g," ")}</span><span style={{color:"#2C2C2A",fontWeight:500,textAlign:"right"}}>{String(v)}</span></div>))}</div>);}
function App(){
  const [st,setSt]=useState({status:"idle",transcript:[],known_facts:{},is_paused:false,browser_status:""});
  const [inp,setInp]=useState("");const [conn,setConn]=useState(false);const [busy,setBusy]=useState(false);
  const txRef=useRef(null);const inpRef=useRef(null);
  const scrollBot=useCallback(()=>{if(txRef.current)txRef.current.scrollTop=txRef.current.scrollHeight;},[]);
  useEffect(()=>{
    fetch("/api/state").then(r=>r.json()).then(s=>{setSt(s);setConn(true);}).catch(()=>{});
    const sock=io(window.location.origin);
    sock.on("connect",()=>setConn(true));sock.on("disconnect",()=>setConn(false));
    sock.on("state",s=>setSt(p=>({...p,...s})));
    sock.on("transcript",e=>setSt(p=>({...p,transcript:[...(p.transcript||[]),e]})));
    sock.on("clear",()=>setSt(p=>({...p,transcript:[]})));
    const t=setInterval(()=>fetch("/api/state").then(r=>r.json()).then(s=>setSt(s)).catch(()=>setConn(false)),2500);
    return()=>{sock.disconnect();clearInterval(t);};
  },[]);
  useEffect(scrollBot,[st.transcript,scrollBot]);
  const post=async(path,body={})=>{setBusy(true);try{const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});return await r.json();}catch(e){console.error(e);}finally{setBusy(false);}};
  const inject=async()=>{const t=inp.trim();if(!t)return;setInp("");await post("/api/inject",{text:t});inpRef.current?.focus();};
  const running=!["idle","done","error"].includes(st.status);
  const tx=st.transcript||[];
  const counts={total:tx.length,user:tx.filter(m=>m.role==="user").length,agent:tx.filter(m=>m.role==="assistant").length,system:tx.filter(m=>m.role==="system").length};
  const card={background:"white",borderRadius:14,border:".5px solid #D3D1C7",padding:"16px"};
  const lbl={fontSize:10,color:"#888780",fontFamily:"'DM Mono',monospace",letterSpacing:"0.06em",marginBottom:12};
  return(
    <div style={{minHeight:"100vh",display:"flex",flexDirection:"column",maxWidth:920,margin:"0 auto",padding:"28px 20px"}}>
      <div style={{display:"flex",alignItems:"center",justifyContent:"space-between",marginBottom:22}}>
        <div style={{display:"flex",alignItems:"center",gap:14}}>
          <div style={{width:48,height:48,borderRadius:13,background:"#085041",display:"flex",alignItems:"center",justifyContent:"center",fontSize:26,flexShrink:0}}>🇷🇼</div>
          <div><h1 style={{fontSize:21,fontWeight:600,color:"#2C2C2A",lineHeight:1.15}}>Irembo Voice Agent</h1><p style={{fontSize:11,color:"#888780",fontFamily:"'DM Mono',monospace"}}>Rwanda Government Services · AI Assistant</p></div>
        </div>
        <div style={{display:"flex",alignItems:"center",gap:7}}>
          <div style={{width:7,height:7,borderRadius:"50%",background:conn?"#1D9E75":"#E24B4A",transition:"background .3s"}}/>
          <span style={{fontSize:10,color:"#888780",fontFamily:"'DM Mono',monospace",letterSpacing:"0.06em"}}>{conn?"CONNECTED":"OFFLINE"}</span>
        </div>
      </div>
      <div style={{...card,padding:"12px 18px",marginBottom:16,display:"flex",alignItems:"center",justifyContent:"space-between",flexWrap:"wrap",gap:10}}>
        <div style={{display:"flex",alignItems:"center",gap:12,flexWrap:"wrap"}}>
          <Badge status={st.status}/>
          {st.browser_status&&<span style={{fontSize:12,color:"#854F0B",fontFamily:"'DM Mono',monospace",maxWidth:300,overflow:"hidden",textOverflow:"ellipsis",whiteSpace:"nowrap"}}>{st.browser_status}</span>}
        </div>
        <Wave active={st.status==="listening"}/>
      </div>
      <div style={{display:"grid",gridTemplateColumns:"1fr 230px",gap:16,flex:1,minHeight:0,alignItems:"start"}}>
        <div style={{display:"flex",flexDirection:"column",gap:12}}>
          <div ref={txRef} style={{...card,height:460,overflowY:"auto",display:"flex",flexDirection:"column"}}>
            {tx.length===0?(
              <div style={{flex:1,display:"flex",flexDirection:"column",alignItems:"center",justifyContent:"center",gap:12}}>
                <div style={{fontSize:48}}>🎙️</div>
                <p style={{color:"#B4B2A9",fontSize:13}}>Press Start to begin your session</p>
                <p style={{color:"#D3D1C7",fontSize:11,fontFamily:"'DM Mono',monospace"}}>Voice + typed messages both work</p>
              </div>
            ):(
              <div style={{display:"flex",flexDirection:"column"}}>{tx.map((m,i)=><Msg key={i} {...m}/>)}</div>
            )}
          </div>
          <div style={{display:"flex",gap:8}}>
            <input ref={inpRef} type="text" value={inp} style={{flex:1}}
              onChange={e=>setInp(e.target.value)}
              onKeyDown={e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();inject();}}}
              placeholder={running?"Type a message (simulates voice)…":"Start a session first…"}
              disabled={!running}/>
            <button className="btn btn-g" onClick={inject} disabled={!running||!inp.trim()}>Send ↵</button>
          </div>
        </div>
        <div style={{display:"flex",flexDirection:"column",gap:12}}>
          <div style={card}>
            <div style={lbl}>CONTROLS</div>
            <div style={{display:"flex",flexDirection:"column",gap:8}}>
              <button className="btn btn-g" onClick={()=>post("/api/start")} disabled={running||busy} style={{width:"100%",justifyContent:"center"}}>▶ Start Session</button>
              <button className={`btn ${st.is_paused?"":"btn-a"}`} onClick={()=>post(st.is_paused?"/api/resume":"/api/pause")} disabled={!running||busy} style={{width:"100%",justifyContent:"center"}}>{st.is_paused?"⏵ Resume":"⏸ Pause"}</button>
              <button className="btn btn-r" onClick={()=>post("/api/stop")} disabled={!running||busy} style={{width:"100%",justifyContent:"center"}}>⏹ Stop</button>
              <div style={{height:.5,background:"#F1EFE8",margin:"4px 0"}}/>
              <button className="btn" onClick={()=>post("/api/clear")} style={{width:"100%",justifyContent:"center"}}>🗑 Clear Log</button>
            </div>
          </div>
          <div style={card}><div style={lbl}>MESSAGE COUNT</div><div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:2}}><Stat label="TOTAL" value={counts.total} color="#085041"/><Stat label="USER" value={counts.user} color="#3C3489"/><Stat label="AGENT" value={counts.agent} color="#0F6E56"/><Stat label="SYSTEM" value={counts.system} color="#888780"/></div></div>
          <div style={card}><div style={lbl}>SESSION DATA</div><Facts facts={st.known_facts}/></div>
        </div>
      </div>
      <div style={{textAlign:"center",marginTop:18,fontSize:10,color:"#D3D1C7",fontFamily:"'DM Mono',monospace",letterSpacing:"0.04em"}}>IREMBO VOICE AGENT · FLASK + SOCKET.IO + REACT</div>
    </div>
  );
}
ReactDOM.createRoot(document.getElementById("root")).render(<App/>);
</script></body></html>"""

@app.route("/")
def index():
    return Response(UI, mimetype="text/html")

@app.route("/api/state")
def api_state():
    return jsonify(_snap())

@app.route("/api/start", methods=["POST"])
def api_start():
    global _thread
    if _thread and _thread.is_alive():
        return jsonify({"ok": False, "msg": "Already running"}), 409
    _thread = threading.Thread(target=_run, daemon=True, name="irembo-agent")
    _thread.start()
    return jsonify({"ok": True})

@app.route("/api/stop", methods=["POST"])
def api_stop():
    try:
        mod = _load()
        if hasattr(mod, "set_listening"): mod.set_listening(False)
        if hasattr(mod, "voice_q"):       mod.voice_q.put("exit")
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500
    return jsonify({"ok": True})

@app.route("/api/pause", methods=["POST"])
def api_pause():
    try:
        mod = _load()
        if hasattr(mod, "voice_q"): mod.voice_q.put("pause")
        update_state(is_paused=True, status="paused")
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500
    return jsonify({"ok": True})

@app.route("/api/resume", methods=["POST"])
def api_resume():
    try:
        mod = _load()
        if hasattr(mod, "voice_q"): mod.voice_q.put("resume")
        update_state(is_paused=False, status="listening")
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500
    return jsonify({"ok": True})

@app.route("/api/inject", methods=["POST"])
def api_inject():
    data = request.get_json(force=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "msg": "Empty"}), 400
    try:
        mod = _load()
        if hasattr(mod, "voice_q"): mod.voice_q.put(text)
        push_msg("user", text)
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500
    return jsonify({"ok": True})

@app.route("/api/clear", methods=["POST"])
def api_clear():
    with _LOCK: STATE["transcript"].clear()
    socketio.emit("clear")
    return jsonify({"ok": True})

@app.route("/api/facts", methods=["POST"])
def api_facts():
    data = request.get_json(force=True) or {}
    with _LOCK: STATE["known_facts"].update(data)
    socketio.emit("state", _snap())
    return jsonify({"ok": True})

@socketio.on("connect")
def on_connect():
    emit("state", _snap())

@socketio.on("inject")
def on_inject(data):
    text = (data.get("text") or "").strip()
    if not text: return
    try:
        mod = _load()
        if hasattr(mod, "voice_q"): mod.voice_q.put(text)
        push_msg("user", text)
    except Exception as e:
        emit("error", {"msg": str(e)})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("=" * 50)
    print("  Irembo Voice Agent")
    print(f"  Open → http://localhost:{port}")
    print(f"  Agent → {BASE_DIR / 'irembo_agent.py'}")
    print("=" * 50)
    socketio.run(app, host="0.0.0.0", port=port, debug=False, allow_unsafe_werkzeug=True)