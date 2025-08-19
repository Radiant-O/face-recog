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

class UserRegisterRequest(BaseModel):
    name: str
    phone: Optional[str] = None
    # Add more fields as needed

@app.get("/")
def root():
    return {"message": "Face Recognition API is running"}

# --- Step 1: Register user info ---
@app.post("/register_user")
async def register_user(user: UserRegisterRequest):
    data = user.dict()
    # Insert user, get id
    result = supabase.table("customers").insert(data).execute()
    if not result.data or len(result.data) == 0:
        raise HTTPException(status_code=500, detail="Failed to register user.")
    user_id = result.data[0]["id"]
    return {"message": "User registered", "user_id": user_id}

# --- Step 2: Register face for user ---
@app.post("/register_face/{user_id}")
async def register_face(user_id: int, file: UploadFile = File(...)):
    image = await file.read()
    img = face_recognition.load_image_file(file.file)
    encodings = face_recognition.face_encodings(img)
    if not encodings:
        raise HTTPException(status_code=400, detail="No face detected.")
    encoding = encodings[0].tolist()
    # Update user record with face encoding
    update = supabase.table("customers").update({"face_encoding": encoding}).eq("id", user_id).execute()
    if update.status_code != 200:
        raise HTTPException(status_code=500, detail="Failed to save face encoding.")
    return {"message": "Face registered for user"}

# --- Recognize user by face only ---
@app.post("/recognize")
async def recognize_customer(file: UploadFile = File(...)):
    image = await file.read()
    img = face_recognition.load_image_file(file.file)
    encodings = face_recognition.face_encodings(img)
    if not encodings:
        raise HTTPException(status_code=400, detail="No face detected.")
    encoding = encodings[0]
    # Fetch all users with face encodings
    response = supabase.table("customers").select("*").execute()
    customers = response.data
    for customer in customers:
        db_encoding = customer.get("face_encoding")
        if db_encoding:
            db_encoding = np.array(db_encoding)
            match = face_recognition.compare_faces([db_encoding], encoding)[0]
            if match:
                # Remove face_encoding from response for privacy
                customer.pop("face_encoding", None)
                return {"message": "User recognized", "data": customer}
    raise HTTPException(status_code=404, detail="User not found.")
