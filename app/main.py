import os
import tempfile
import uuid

import numpy as np

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config as C
from . import extract, chunker, llm, store, rag, images


# Create the FastAPI application.
app = FastAPI(title="AI Tutor")


# Make the static folder accessible through the /static URL.
app.mount("/static", StaticFiles(directory="static"), name="static")


# Load image metadata once when the application starts.
IMAGES = images.load_images()

# Image embeddings will be created only when needed.
IMG_VECS = None


# --------------------------------------------------
# HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():
    return FileResponse("static/index.html")


# --------------------------------------------------
# PDF UPLOAD ENDPOINT
# --------------------------------------------------

@app.post("/upload")
async def upload(file: UploadFile = File(...)):

    # Check whether the uploaded filename ends with .pdf.
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")

    # Read the uploaded file.
    data = await file.read()

    # Check the maximum allowed file size.
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(
            413,
            f"PDF larger than {C.MAX_PDF_MB} MB"
        )

    # Check whether the file has a PDF signature.
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")

    # Temporarily save the uploaded PDF.
    with tempfile.NamedTemporaryFile(
        suffix=".pdf",
        delete=False
    ) as t:
        t.write(data)
        path = t.name

    # Extract text from the PDF.
    try:
        pages = extract.extract_pages(path)

    except ValueError as e:
        raise HTTPException(422, str(e))

    finally:
        os.unlink(path)

    # Divide extracted text into chunks.
    chunks = chunker.chunk_pages(pages)

    if not chunks:
        raise HTTPException(422, "No usable text found")

    # Generate embeddings in batches of 16 chunks.
    vecs = []

    for i in range(0, len(chunks), 16):

        batch = [
            "search_document: " + c["text"]
            for c in chunks[i:i + 16]
        ]

        vecs.append(llm.embed(batch))

    # Generate a unique ID for this uploaded topic.
    topic_id = uuid.uuid4().hex[:12]

    # Save chunks and their embeddings.
    store.save(topic_id, chunks, np.vstack(vecs))

    return {
        "topicId": topic_id,
        "pages": len(pages),
        "chunks": len(chunks)
    }


# --------------------------------------------------
# CHAT REQUEST MODEL
# --------------------------------------------------

class ChatIn(BaseModel):

    topicId: str

    question: str = Field(
        min_length=2,
        max_length=500
    )


# --------------------------------------------------
# CHAT ENDPOINT
# --------------------------------------------------

@app.post("/chat")
def chat(body: ChatIn):

    global IMG_VECS

    # Load the stored topic.
    try:
        t = store.load(body.topicId)

    except ValueError:
        raise HTTPException(400, "Invalid topicId")

    if t is None:
        raise HTTPException(
            404,
            "Unknown topicId - upload a PDF first"
        )

    # Separate the chunks and their embeddings.
    chunks, vecs = t

    # Remove unnecessary spaces from the question.
    q = body.question.strip()

    if not q:
        raise HTTPException(400, "Empty question")

    # Generate a grounded answer using RAG.
    res = rag.answer(q, chunks, vecs)

    # Build image embeddings only once.
    if IMG_VECS is None:
        IMG_VECS = images.build_image_index(IMAGES)

    # Select the best matching educational image.
    img = images.pick_image(
        q,
        res["answer"],
        IMAGES,
        IMG_VECS,
        grounded=res["grounded"]
    )

    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "debug": {
            "top_score": round(res["top_score"], 3)
        }
    }


# --------------------------------------------------
# LIST IMAGES ENDPOINT
# --------------------------------------------------

@app.get("/images/{topic_id}")
def list_images(topic_id: str):

    # Check whether the topic exists.
    try:
        t = store.load(topic_id)

    except ValueError:
        raise HTTPException(400, "Invalid topicId")

    if t is None:
        raise HTTPException(404, "Unknown topicId")

    # Return image metadata along with image URLs.
    return [
        {
            **i,
            "url": f"/static/images/{i['filename']}"
        }
        for i in IMAGES
    ]
