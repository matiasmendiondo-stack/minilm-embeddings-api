
import os
import urllib.request

os.makedirs("models", exist_ok=True)

files = {
    "models/model_quantized.onnx":
        "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx",

    "models/tokenizer.json":
        "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json"
}

for destination, url in files.items():
    if os.path.exists(destination):
        print(f"Already downloaded: {destination}")
        continue

    print(f"Downloading {destination}...")

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "MiniLM-Embeddings-API"}
    )

    with urllib.request.urlopen(request, timeout=300) as response:
        with open(destination, "wb") as output:
            output.write(response.read())

    print(f"Downloaded: {destination}")

print("Model files ready.")
