import faiss
import numpy as np

embeddings = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [0.8, 0.6]
], dtype=np.float32)

# Step 1: Normalize embeddings
faiss.normalize_L2(embeddings)

# Step 2: Determine embedding dimension
dimension = embeddings.shape[1]

# TODO 1: Create an IndexFlatIP index
index = faiss.IndexFlatIP(dimension)
# TODO 2: Add the embeddings to the index
index.add(embeddings)

# TODO 3: Print the number of stored vectors
print("Number of vectors:", index.ntotal)
query = np.array([[1.0, 0.0]], dtype=np.float32)

# TODO 1: Normalize the query
faiss.normalize_L2(query)
# TODO 2: Search for the 2 nearest vectors
k = 2
distances, indices = index.search(query, k)

# TODO 3: Print distances and indices
print("Distances:", distances)
print("Indices:", indices)
