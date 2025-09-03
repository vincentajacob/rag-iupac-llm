import os
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModel
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document
from langchain_core.embeddings import Embeddings


class SciBERTEmbeddings(Embeddings):
    """
    Embeddings class that uses a locally saved SciBERT model
    (no internet required once downloaded).
    """

    def __init__(self, model_name="allenai/scibert_scivocab_uncased", device="cpu"):
        # Always point to local folder where you pre-downloaded SciBERT
        local_model_path = Path("models/scibert_scivocab_uncased")

        if not local_model_path.exists():
            raise FileNotFoundError(
                f"SciBERT model not found in {local_model_path}. "
                "Download it first (online node) using:\n"
                "   huggingface-cli download allenai/scibert_scivocab_uncased --local-dir models/scibert_scivocab_uncased"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(local_model_path)
        self.model = AutoModel.from_pretrained(local_model_path).to(device)
        self.device = device

    def embed_query(self, text: str):
        return self._embed([text])[0]

    def embed_documents(self, texts):
        return self._embed(texts)

    def _embed(self, texts):
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1).cpu().numpy()

        return embeddings.tolist()


class VectorStoreBuilder:
    """
    Handles building and saving/loading FAISS vectorstore with SciBERT embeddings.
    """

    def __init__(self, config):
        model_name = config["embeddings"]["model_name"]
        device = config["embeddings"].get("device", "cpu")

        self.embeddings = SciBERTEmbeddings(model_name=model_name, device=device)

    def build_and_save(self, chunks_path, vectorstore_path):
        """
        Build FAISS vectorstore from JSON chunks and save locally.
        """
        print(f"--> Loading chunks from {chunks_path}")
        with open(chunks_path, "r") as f:
            chunks = json.load(f)

        # Ensure chunks are converted into LangChain Document objects
        documents = [
            Document(
                page_content=chunk if isinstance(chunk, str) else chunk.get("text", ""),
                metadata=chunk.get("metadata", {}) if isinstance(chunk, dict) else {},
            )
            for chunk in chunks
        ]

        print(f"--> Building FAISS vectorstore with {len(documents)} documents...")
        vectorstore = FAISS.from_documents(documents, self.embeddings)

        # Save to disk
        os.makedirs(vectorstore_path, exist_ok=True)
        vectorstore.save_local(vectorstore_path)
        print(f"✅ Vectorstore saved to {vectorstore_path}")

        return vectorstore

