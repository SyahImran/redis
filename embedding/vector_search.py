import redis
from redis.commands.search.field import TextField, TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition
from redis.commands.search.query import Query
import numpy as np
from sentence_transformers import SentenceTransformer


# Get a Redis connection
r = redis.Redis(host='redis-18554.c56.east-us.azure.cloud.redislabs.com', 
                port=18554,
                username="default",
                password="0U9Bc0UJlDtvBo8G7izYENU6dj70BcrC")

# Define the model we want to use 
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# Create the index
index_def = IndexDefinition(prefix=["doc:"]) # tells Redis to index keys that start with "doc:"
schema = (  TextField("content", as_name="content"), # tells Redis to index the "content" field
            TagField("genre", as_name="genre"), # tells Redis to index the "genre" field
            VectorField("embedding", "HNSW", {"TYPE": "FLOAT32", "DIM": 384, "DISTANCE_METRIC": "COSINE"}))
            # tells Redis to index the "embedding" field using the HNSW algorithm
            # HNSW is a heuristic for approximate nearest neighbor search
            # FLOAT32 is the data type of the embedding
            # 384 is the dimension of the embedding
            # COSINE is the distance metric
r.ft('doc_idx').create_index(schema, definition=index_def)

# Import sample data
r.hset('doc:1', mapping = {'embedding': model.encode("That is a very happy person").astype(np.float32).tobytes(), 'genre': 'persons', 'content': "That is a very happy person"})
r.hset('doc:2', mapping = {'embedding': model.encode("That is a happy dog").astype(np.float32).tobytes(), 'genre': 'pets', 'content': "That is a happy dog"})
r.hset('doc:3', mapping = {'embedding': model.encode("Today is a sunny day").astype(np.float32).tobytes(), 'genre': 'weather', 'content': "Today is a sunny day"})

# This is the test sentence
sentence = "That is a happy person"

q = Query("*=>[KNN 2 @embedding $vec AS score]").return_field("score").return_field("content").dialect(2)
res = r.ft("doc_idx").search(q, query_params={"vec": model.encode(sentence).astype(np.float32).tobytes()})
print(res)