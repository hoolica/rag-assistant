"""Reclassement des candidats par un cross-encoder multilingue, exécuté en local avec ONNX (sans PyTorch).

La recherche compare des vecteurs calculés séparément ; le cross-encoder lit la question et le passage ensemble.
Plus juste mais trop lent pour tout l'index : il ne relit que les meilleurs candidats.

  python -m rag_assistant.reranker    # télécharge le modèle (environ 490 Mo) dans RERANKER_DIR
"""

from __future__ import annotations

import hashlib
import urllib.request
from functools import lru_cache
from pathlib import Path

from . import config

MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REVISION = "1427fd652930e4ba29e8149678df786c240d8825"  # version figée, pour des mesures reproductibles
FILES = {  # nom local : (chemin dans le dépôt, SHA-256)
    "model.onnx": ("onnx/model.onnx", "3e9a03ed1e966f7c5288dd4230e3d6a9bf5e3a170a06f1f4241c5bca12c6487c"),
    "tokenizer.json": ("tokenizer.json", "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626"),
}
MAX_TOKENS = 512  # limite du modèle ; un passage de 800 caractères tient largement
PAD_ID = 1
BATCH = 8  # passages relus à la fois : mêmes notes que tous ensemble, mais mémoire limitée


class Reranker:
    def __init__(self, directory: Path):
        import onnxruntime
        from tokenizers import Padding, Tokenizer, Truncation

        missing = [f for f in FILES if not (directory / f).exists()]
        if missing:
            raise FileNotFoundError(f"Reranker absent de {directory} ({', '.join(missing)}). "
                                    "Lancer : python -m rag_assistant.reranker")
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        tokenizer.truncation = Truncation(MAX_TOKENS, strategy="only_second")  # on ne coupe jamais la question
        tokenizer.padding = Padding(pad_id=PAD_ID, pad_token="<pad>")
        self.tokenizer = tokenizer.compile()
        self.session = onnxruntime.InferenceSession(str(directory / "model.onnx"), providers=["CPUExecutionProvider"])

    def score(self, question: str, passages: list[str]) -> list[float]:
        """Une note par passage : plus elle est haute, mieux il répond. Sans échelle fixe, elle peut être négative."""
        import numpy as np

        scores: list[float] = []
        for i in range(0, len(passages), BATCH):
            enc = self.tokenizer.encode_batch([(question, p) for p in passages[i : i + BATCH]])
            logits = self.session.run(None, {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            })[0]
            scores += [float(x) for x in logits.reshape(-1)]
        return scores


@lru_cache(maxsize=1)
def load_reranker(directory: Path) -> Reranker:
    """Un seul exemplaire en mémoire, même si plusieurs assistants s'en servent."""
    return Reranker(directory)


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (remote, expected) in FILES.items():
        path = directory / name
        if path.exists() and file_hash(path) == expected:
            print(f"{name} : déjà présent")
            continue
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{remote}", tmp)
        if file_hash(tmp) != expected:
            tmp.unlink()
            raise SystemExit(f"{name} : empreinte inattendue, fichier rejeté.")
        tmp.replace(path)
        print(f"{name} : téléchargé et vérifié")


if __name__ == "__main__":
    download(config.RERANKER_DIR)
