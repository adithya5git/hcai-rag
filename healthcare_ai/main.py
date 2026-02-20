from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import easyocr
from PIL import Image
import io
import numpy as np
from rag.engine import rag_answer

app = FastAPI(title="Healthcare Multi-Agent AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

reader = easyocr.Reader(['en'])

class UserInput(BaseModel):
    text: str

# ---------------- FIRST AID ----------------
@app.post("/chat/firstaid")
def first_aid_chat(user: UserInput):
    text = user.text.lower()

    allowed = ["bleeding", "cpr", "burn", "choking", "injury"]

    if not any(word in text for word in allowed):
        return {"response": "This assistant handles first aid only."}

    result = rag_answer(text)
    return {"response": result["answer"]}

# ---------------- DRUG INFO ----------------
@app.post("/chat/drug")
def drug_chat(user: UserInput):
    text = user.text.lower()

    banned = ["bleeding", "cpr", "burn", "choking"]

    if any(word in text for word in banned):
        return {"response": "This assistant handles medicines only."}

    result = rag_answer(text)
    return {"response": result["answer"]}

# OCR for drug assistant
@app.post("/ocr")
async def ocr_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    image_np = np.array(image)

    results = reader.readtext(image_np)
    extracted_text = " ".join([text for (_, text, _) in results])

    result = rag_answer(extracted_text)
    return {
        "extracted": extracted_text,
        "response": result["answer"]
    }

# ---------------- HOSPITAL ----------------
@app.post("/chat/hospital")
def hospital_chat(user: UserInput):
    text = user.text.lower()

    if "appointment" in text:
        return {"response": "Appointment booked with Dr. Sharma tomorrow at 10 AM."}

    if "doctor" in text:
        return {"response": "Available doctors: Dr. Sharma, Dr. Mehta, Dr. Khan."}

    return {"response": "Hospital assistant handles bookings and doctors only."}
