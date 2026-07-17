"""
Irembo RAG Retriever
===================

Question
    |
    ↓
Embedding
    |
    ↓
Weaviate similarity search
    |
    ↓
Relevant context
"""


import requests
import weaviate


from rag.config import (

    OLLAMA_EMBED_URL,

    EMBED_MODEL,

    WEAVIATE_URL,

    WEAVIATE_API_KEY,

    COLLECTION_NAME,

    TOP_K_RESULTS

)



_client=None
_collection=None



# ------------------------------------------------
# Initialize database connection
# ------------------------------------------------

def init_rag():

    global _client
    global _collection


    _client = (
        weaviate.connect_to_weaviate_cloud(

            cluster_url=WEAVIATE_URL,


            auth_credentials=
            weaviate.auth.AuthApiKey(
                WEAVIATE_API_KEY
            )

        )
    )


    _collection = (
        _client.collections.get(
            COLLECTION_NAME
        )
    )


    print(
        "[RAG] Connected to Weaviate"
    )



# ------------------------------------------------
# Create query embedding
# ------------------------------------------------

def embed_query(text):

    response=requests.post(

        OLLAMA_EMBED_URL,

        json={

            "model": EMBED_MODEL,

            "prompt": text

        },

        timeout=60

    )


    response.raise_for_status()


    return response.json()["embedding"]



# ------------------------------------------------
# Retrieve context
# ------------------------------------------------

def get_rag_context(
    query
):


    if _collection is None:

        raise RuntimeError(
            "RAG not initialized. Call init_rag() first."
        )



    vector=embed_query(
        query
    )


    results=_collection.query.near_vector(

        near_vector=vector,

        limit=TOP_K_RESULTS,

        return_properties=[

            "text"

        ]

    )



    contexts=[]


    for obj in results.objects:

        contexts.append(
            obj.properties["text"]
        )


    return "\n\n".join(
        contexts
    )