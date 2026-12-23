"""Run: python -m scripts.eval Sound.pdf"""

import sys
import json
import numpy as np

from app import extract, chunker, llm, rag, images

REFUSAL = "I couldn't find that in this chapter."

# 1. Extract and chunk the PDF
pdf = sys.argv[1]
pages = extract.extract_pages(pdf)
chunks = chunker.chunk_pages(pages)

# 2. Build text embeddings
vecs = np.vstack([
    llm.embed([
        "search_document: " + c["text"]
        for c in chunks[i:i + 16]
    ])
    for i in range(0, len(chunks), 16)
])

# 3. Build image embeddings
items = images.load_images()
iv = images.build_image_index(items)

# 4. Load golden test questions
with open("tests/golden.json", encoding="utf-8") as f:
    gold = json.load(f)

ok_gate = 0
ok_words = 0
word_tests = 0
ok_img = 0

print(
    f"{'question':48} {'gate':6} {'words':6} {'image':8}"
)

# 5. Test every question
for g in gold:
    r = rag.answer(g["q"], chunks, vecs)

    answer = r["answer"].strip()
    answer_lower = answer.lower()

    # Check whether the system answered or refused correctly
    if g.get("expect_refusal"):
        gate_ok = answer == REFUSAL
    else:
        gate_ok = (
            r["grounded"]
            and answer != REFUSAL
        )

    # Check expected keywords in the generated answer
    expected_words = g.get("expect_words", [])

    if expected_words:
        word_tests += 1
        words_ok = all(
            word.lower() in answer_lower
            for word in expected_words
        )
        ok_words += words_ok
        word_status = "OK" if words_ok else "CHECK"
    else:
        word_status = "-"

    # Check whether the correct image was selected
    img = images.pick_image(
        g["q"],
        answer,
        items,
        iv,
        r["grounded"]
    )

    image_id = img["id"] if img else None
    image_ok = image_id == g["expect_image"]

    ok_gate += gate_ok
    ok_img += image_ok

    print(
        f"{g['q'][:47]:48} "
        f"{'OK' if gate_ok else 'CHECK':6} "
        f"{word_status:6} "
        f"{str(image_id):8}"
        f"{'OK' if image_ok else 'CHECK'}"
    )

# 6. Print evaluation summary
print("\nEvaluation summary")
print(f"Answer gating: {ok_gate}/{len(gold)}")
print(f"Expected keywords: {ok_words}/{word_tests}")
print(f"Image matching: {ok_img}/{len(gold)}")
