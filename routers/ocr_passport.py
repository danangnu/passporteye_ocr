# routers/ocr.py
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
import base64

from services.ocr_passport import process_image_bytes

router = APIRouter()

class Base64ImageIn(BaseModel):
    image_b64: str

@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image")
    contents = await file.read()
    result = process_image_bytes(contents)
    return result

@router.post("/upload_base64")
async def upload_base64(payload: Base64ImageIn):
    try:
        img_bytes = base64.b64decode(payload.image_b64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64: {e}")
    result = process_image_bytes(img_bytes)
    return result
