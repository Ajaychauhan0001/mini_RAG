"""Create the Pinecone index (dense, 1024-d, cosine, serverless) and print its host.

Usage (from the project root, venv active):   python create_index.py
Needs PINECONE_API_KEY in .env. Safe to re-run: if the index exists it just prints the host.
"""
import os
import sys
import time

import httpx
from dotenv import load_dotenv

load_dotenv()
KEY = os.environ.get("PINECONE_API_KEY", "")
NAME = os.environ.get("PINECONE_INDEX_NAME", "mini-rag")
DIM = int(os.environ.get("EMBED_DIM", "1024"))
CLOUD = os.environ.get("PINECONE_CLOUD", "aws")
REGION = os.environ.get("PINECONE_REGION", "us-east-1")

if not KEY:
    sys.exit("PINECONE_API_KEY is empty. Put it in .env first.")

H = {"Api-Key": KEY, "X-Pinecone-Api-Version": "2025-10", "Content-Type": "application/json"}
BASE = "https://api.pinecone.io/indexes"

r = httpx.post(BASE, headers=H, timeout=60, json={
    "name": NAME, "vector_type": "dense", "dimension": DIM, "metric": "cosine",
    "spec": {"serverless": {"cloud": CLOUD, "region": REGION}},
})
if r.status_code not in (200, 201, 409):
    sys.exit(f"Create failed: HTTP {r.status_code}\n{r.text}")
print("Index already exists, reading it." if r.status_code == 409 else "Index create requested.")

for _ in range(30):
    info = httpx.get(f"{BASE}/{NAME}", headers=H, timeout=30).json()
    if info.get("status", {}).get("ready"):
        break
    print("waiting for index to be ready...")
    time.sleep(5)

print(f"\nname: {info.get('name')}  dimension: {info.get('dimension')}  metric: {info.get('metric')}")
print(f"\nPut this in .env:\nPINECONE_INDEX_HOST={info.get('host')}")