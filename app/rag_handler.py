import json

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

encoder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
client = QdrantClient(path="../qdrant_storage")


def init_qdrant():
    client.recreate_collection(
        collection_name="faq",
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

    with open("../data/qa_pairs.json", "r", encoding="utf-8") as f:
        qa_pairs = json.load(f)

    points = []
    for i, pair in enumerate(qa_pairs):
        vector = encoder.encode(pair["question"])
        points.append(PointStruct(id=i, vector=vector, payload=pair))

    client.upsert(collection_name="faq", points=points)


def get_answer(question):
    vector = encoder.encode(question)
    search_result = client.search(collection_name="faq", query_vector=vector, limit=1)
    if search_result:
        return search_result[0].payload["answer"]
    return "Извините, я не нашел ответа на ваш вопрос."
