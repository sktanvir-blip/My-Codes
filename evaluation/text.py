from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from regex import _regex

documents = [
    "The cat is on the roof.",
    "A dog is in the garden.",
    "The sun is shining brightly.",
    "The cat is sleeping on the roof.",
]
Model=SentenceTransformer('all-MiniLM-L6-v2')
DocEmbeddings=Model.encode(documents)

query = "Where is the cat?"
QEmbeddings=Model.encode([query])

Similarities=cosine_similarity(QEmbeddings,DocEmbeddings)

most_similar_index=np.argmax(Similarities)

print(f"Most similar document: {documents[most_similar_index]}")