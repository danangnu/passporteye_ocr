# Passport & Driver License OCR (FastAPI + Tesseract)

Backend-only service for extracting text and fields from Indian Passport and Driver License images.

## Features
- FastAPI backend
- Tesseract OCR with preprocessing (OpenCV)
- Document contour detection + perspective warp
- Simple heuristics for Passport MRZ and Driver License number/date parsing
- Endpoints:
  - `/health`
  - `/ocr/upload` (multipart image)
  - `/ocr/upload_base64` (base64 JSON)

## Setup

### 1. Install Tesseract
- **Windows**: Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki)
- **Linux (Debian/Ubuntu)**:
  ```bash
  sudo apt-get install -y tesseract-ocr
