import { useState, useRef } from "react";
import axios from "axios";

function App() {
  const [status, setStatus] = useState("Idle");
  const [text, setText] = useState("Click mic and speak");

  const mediaRecorderRef = useRef(null);
  const audioChunks = useRef([]);

  const speak = (msg) => {
    const utterance = new SpeechSynthesisUtterance(msg);
    utterance.lang = "en-US";
    window.speechSynthesis.speak(utterance);
  };

  const startRecording = async () => {
    setStatus("Listening...");

    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

    const mediaRecorder = new MediaRecorder(stream);
    mediaRecorderRef.current = mediaRecorder;

    audioChunks.current = [];

    mediaRecorder.ondataavailable = (event) => {
      audioChunks.current.push(event.data);
    };

    mediaRecorder.onstop = async () => {
      const audioBlob = new Blob(audioChunks.current, { type: "audio/wav" });

      // Send to backend
      const formData = new FormData();
      formData.append("audio", audioBlob);

      setStatus("Transcribing...");
      const res1 = await axios.post("http://127.0.0.1:8000/transcribe", formData);

      const userText = res1.data.text;
      setText(userText);

      setStatus("Thinking...");
      const res2 = await axios.post("http://127.0.0.1:8000/chat", {
        message: userText,
      });

      const reply = res2.data.response;
      setText(reply);

      speak(reply);
      setStatus("Idle");
    };

    mediaRecorder.start();

    // Auto stop after 4 sec (you can improve later)
    setTimeout(() => {
      mediaRecorder.stop();
    }, 4000);
  };

  return (
    <div className="h-screen flex flex-col items-center justify-center bg-gray-900 text-white">

      <h1 className="text-3xl mb-6">🔊 Irembo Voice Assistant</h1>

      <p className="text-xl mb-10 text-center px-10">
        {text}
      </p>

      <button
        onClick={startRecording}
        className="bg-blue-500 hover:bg-blue-700 text-white text-4xl rounded-full w-40 h-40 flex items-center justify-center shadow-lg"
      >
        🎤
      </button>

      <p className="mt-6">Status: {status}</p>

    </div>
  );
}

export default App;