import json
import os
import numpy as np

from . import config as C, llm


def load_images(path="data/images.json"):
    """Load image metadata and check that every image file exists."""

    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)

    for it in items:
        image_path = os.path.join(
            "static",
            "images",
            it["filename"]
        )

        assert os.path.exists(image_path), (
            f"Missing image: {it['filename']}"
        )

    return items


def image_text(it):
    """Prepare image metadata text for embedding."""

    return (
        f"search_document: {it['title']}. "
        f"{', '.join(it['keywords'])}. "
        f"{it['description']}"
    )


def build_image_index(items):
    """Create embeddings for all image descriptions."""

    texts = [image_text(item) for item in items]

    return llm.embed(texts)


def pick_image(query, answer_text, items, img_vecs, grounded=True):
    """
    Select ONE best matching image or return None.

    Score =
        0.6 * question similarity
        + 0.4 * answer similarity
        + keyword bonus
    """

    # Do not show an image if the answer is not grounded.
    if not grounded or answer_text.strip() == "I couldn't find that in this chapter.":
        return None
    # Create embeddings for the question and answer.
    qv = llm.embed([
        "search_query: " + query,
        "search_query: " + answer_text[:500]
    ])

    # Calculate similarity between every image and both queries.
    s = (
        0.6 * (img_vecs @ qv[0])
        + 0.4 * (img_vecs @ qv[1])
    )

    # Add a small keyword bonus.
    ql = (query + " " + answer_text).lower()

    for j, it in enumerate(items):
        s[j] += 0.03 * sum(
            keyword.lower() in ql
            for keyword in it["keywords"]
        )

    # Find the image with the highest score.
    j = int(np.argmax(s))

    # Return no image if the best score is too low.
    if s[j] < C.IMG_MIN_SIM:
        return None

    # Return the selected image and its details.
    return {
        **items[j],
        "url": f"/static/images/{items[j]['filename']}",
        "score": round(float(s[j]), 3)
    }
