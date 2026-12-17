import os
from pathlib import Path
from huggingface_hub import snapshot_download
import torch
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"
INDEX_DIR = "faiss_index"
HF_DATASET_REPO = "NausheenAli/agrisearch-faiss-index"


def get_embeddings():
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"[retrieval_utils] Embedding device: {device}")

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
    )


def ensure_faiss_index(index_dir: str = INDEX_DIR):
    index_path = Path(index_dir)
    if not (index_path / "index.faiss").exists():
        print(f"[retrieval_utils] Downloading FAISS index from {HF_DATASET_REPO}...")
        snapshot_download(
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            local_dir=index_dir,
            token=os.getenv("HF_TOKEN"),
        )


def load_vector_store(index_dir: str = INDEX_DIR):
    ensure_faiss_index(index_dir)
    embeddings = get_embeddings()
    return FAISS.load_local(
        index_dir,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def docs_to_records(docs):
    seen_sources = set()
    records = []
    for doc in docs:
        meta = doc.metadata
        source_id = meta.get("source_id")
        if source_id in seen_sources:
            continue
        seen_sources.add(source_id)
        records.append({
            "title": meta.get("title"),
            "abstract": meta.get("abstract"),
            "date": meta.get("date"),
            "subject": meta.get("subject"),
            "source_id": source_id,
        })
    return records