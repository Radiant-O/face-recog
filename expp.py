from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import Optional
import face_recognition
import numpy as np
from supabase import create_client, Client
import os

app = FastAPI()

# --- Supabase setup ---
SUPABASE_URL = os.getenv("SUPABASE_URL", "your_supabase_url")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "your_supabase_key")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

class RegisterRequest(BaseModel):
    name: str
    phone: Optional[str] = None
    # Add more fields as needed

@app.get("/")
def root():
    return {"message": "Face Recognition API is running"}

# --- Register new customer ---
@app.post("/register")
async def register_customer(
    file: UploadFile = File(...),
    name: str = "",
    phone: str = ""
):
    # Read image
    image = await file.read()
    np_img = np.frombuffer(image, np.uint8)
    img = face_recognition.load_image_file(file.file)
    encodings = face_recognition.face_encodings(img)
    if not encodings:
        raise HTTPException(status_code=400, detail="No face detected.")
    encoding = encodings[0].tolist()
    # Store in Supabase
    data = {
        "name": name,
        "phone": phone,
        "face_encoding": encoding
    }
    supabase.table("customers").insert(data).execute()
    return {"message": "Customer registered successfully"}

# --- Recognize customer ---
@app.post("/recognize")
async def recognize_customer(file: UploadFile = File(...)):
    image = await file.read()
    np_img = np.frombuffer(image, np.uint8)
    img = face_recognition.load_image_file(file.file)
    encodings = face_recognition.face_encodings(img)
    if not encodings:
        raise HTTPException(status_code=400, detail="No face detected.")
    encoding = encodings[0]
    # Fetch all encodings from Supabase
    response = supabase.table("customers").select("*").execute()
    customers = response.data
    for customer in customers:
        db_encoding = np.array(customer["face_encoding"])
        match = face_recognition.compare_faces([db_encoding], encoding)[0]
        if match:
            return {"message": "Customer recognized", "data": customer}
    raise HTTPException(status_code=404, detail="Customer not found.")
