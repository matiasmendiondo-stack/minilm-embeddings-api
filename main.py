
import os
import time
import numpy as np
import onnxruntime as ort

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from tokenizers import Tokenizer

app = FastAPI(title="MiniLM OpenAI Compatible Embeddings API")

MODEL_PATH = "models/model_quantized.onnx"
TOKENIZER_PATH = "models/tokenizer.json"

session = None
tokenizer = None


class EmbeddingRequest(BaseModel):
    inputs: str | list[str] | None = None
    input: str | list[str] | None = None
    text: str | list[str] | None = None
    model: str | None = None


@app.on_event("startup")
def load_model():
    global session, tokenizer

    session = ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding(
        pad_id=0,
        pad_token="[PAD]"
    )

    print("MiniLM model loaded successfully")


def authenticate(authorization):
    expected_token = os.environ.get("MULESOFT_TOKEN")

    if expected_token:
        supplied_token = (
            authorization.replace("Bearer ", "", 1)
            if authorization else ""
        )

        if supplied_token != expected_token:
            raise HTTPException(status_code=401, detail="Unauthorized")


def generate_embeddings(texts):
    encoded = tokenizer.encode_batch(texts)

    input_ids = np.array(
        [item.ids for item in encoded],
        dtype=np.int64
    )

    attention_mask = np.array(
        [item.attention_mask for item in encoded],
        dtype=np.int64
    )

    token_type_ids = np.array(
        [item.type_ids for item in encoded],
        dtype=np.int64
    )

    available_inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids
    }

    model_inputs = {
        item.name: available_inputs[item.name]
        for item in session.get_inputs()
        if item.name in available_inputs
    }

    outputs = session.run(None, model_inputs)
    result = outputs[0]

    if result.ndim == 3:
        mask = attention_mask[:, :, None].astype(np.float32)

        embeddings = (
            (result * mask).sum(axis=1) /
            np.maximum(mask.sum(axis=1), 1e-9)
        )
    elif result.ndim == 2:
        embeddings = result
    else:
        raise HTTPException(
            status_code=500,
            detail="Unexpected model output shape"
        )

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)

    return embeddings.astype(float).tolist(), encoded


@app.get("/")
def health():
    return {
        "service": "MiniLM Embeddings API",
        "status": "online",
        "model": "all-MiniLM-L6-v2",
        "dimensions": 384
    }


@app.post("/")
def embeddings(
    body: EmbeddingRequest,
    authorization: str | None = Header(default=None)
):
    authenticate(authorization)

    inputs = body.inputs or body.input or body.text

    if isinstance(inputs, str):
        texts = [inputs]
    elif isinstance(inputs, list):
        texts = inputs
    else:
        raise HTTPException(
            status_code=400,
            detail="Expected inputs, input or text"
        )

    if not texts or len(texts) > 32:
        raise HTTPException(
            status_code=400,
            detail="Expected between 1 and 32 texts"
        )

    if not all(isinstance(t, str) and t.strip() for t in texts):
        raise HTTPException(
            status_code=400,
            detail="All inputs must be non-empty strings"
        )

    vectors, _ = generate_embeddings(texts)
    return vectors


@app.post("/v1/embeddings")
def openai_embeddings(
    body: EmbeddingRequest,
    authorization: str | None = Header(default=None)
):
    authenticate(authorization)

    inputs = body.input

    if isinstance(inputs, str):
        texts = [inputs]
    elif isinstance(inputs, list):
        texts = inputs
    else:
        raise HTTPException(
            status_code=400,
            detail="Expected input as string or array of strings"
        )

    if not texts or len(texts) > 32:
        raise HTTPException(
            status_code=400,
            detail="Expected between 1 and 32 texts"
        )

    if not all(isinstance(t, str) and t.strip() for t in texts):
        raise HTTPException(
            status_code=400,
            detail="All inputs must be non-empty strings"
        )

    vectors, encoded = generate_embeddings(texts)

    data = [
        {
            "object": "embedding",
            "index": index,
            "embedding": vector
        }
        for index, vector in enumerate(vectors)
    ]

    prompt_tokens = sum(len(item.ids) for item in encoded)

    return {
        "object": "list",
        "data": data,
        "model": body.model or "all-MiniLM-L6-v2",
        "usage": {
            "prompt_tokens": prompt_tokens,
            "total_tokens": prompt_tokens
        }
    }
