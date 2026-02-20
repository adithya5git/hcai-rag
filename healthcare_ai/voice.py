# voice.py
import whisper
import sounddevice as sd
import scipy.io.wavfile as wav
import pyttsx3
import time
from rag.engine import rag_answer
from main import detect_intent

# Load models
model = whisper.load_model("base")
engine = pyttsx3.init()

voices = engine.getProperty('voices')
engine.setProperty('voice', voices[1].id)  # change 0/1 if needed

def record_audio():
    fs = 16000
    seconds = 6
    print("Listening... Speak now")
    audio = sd.rec(
        int(seconds * fs),
        samplerate=fs,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    wav.write("input.wav", fs, audio)

def speak(text):
    print("Speaking...")
    engine.say(text)
    engine.runAndWait()

while True:
    mode = input("\nType 't' for text or press Enter for voice: ").strip().lower()

    if mode == "t":
        user_text = input("Type your question: ").strip()
    else:
        record_audio()
        result = model.transcribe("input.wav")
        user_text = result["text"].strip()
        print("You said:", user_text)

    # Silence check
    if len(user_text) < 3:
        print("No input detected.")
        continue

    # Emergency / appointment logic
    intent = detect_intent(user_text)

    if intent == "emergency":
        response = "This may be critical. Call emergency services immediately."

    elif intent == "appointment":
        response = "Which doctor and date?"

    else:
        result = rag_answer(user_text)
        score = result["score"]

        # Knowledge gate (THIS is the magic)
        if score > 1.2:
            response = (
                "I’m designed to help with healthcare topics like symptoms, "
                "first aid, and medicines."
            )
        else:
            response = result["answer"]

    print("AI:", response)
    speak(response)
    time.sleep(1)
