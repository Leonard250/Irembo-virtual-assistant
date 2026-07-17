"""
Irembo RAG Knowledge Ingestion
==============================

TXT document
      |
      ↓
Chunking
      |
      ↓
Ollama nomic-embed-text
      |
      ↓
Weaviate Cloud
"""


import requests
import weaviate
import weaviate.classes as wvc

from tqdm import tqdm

from rag.config import (
    OLLAMA_EMBED_URL,
    EMBED_MODEL,
    WEAVIATE_URL,
    WEAVIATE_API_KEY,
    COLLECTION_NAME,
    DOCUMENT_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)



# ------------------------------------------------
# Load document
# ------------------------------------------------

def load_document():

    with open(
        DOCUMENT_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return file.read()



# ------------------------------------------------
# Chunk document
# ------------------------------------------------

def chunk_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    words=text.split()

    chunks=[]

    start=0


    while start < len(words):

        end=start+chunk_size


        chunk=" ".join(
            words[start:end]
        )


        chunks.append(chunk)


        start += (
            chunk_size-overlap
        )


    return chunks



# ------------------------------------------------
# Generate embedding
# ------------------------------------------------

def create_embedding(text):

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
# Connect Weaviate
# ------------------------------------------------

def connect_weaviate():

    client = weaviate.connect_to_weaviate_cloud(

        cluster_url=WEAVIATE_URL,

        auth_credentials=
        weaviate.auth.AuthApiKey(
            WEAVIATE_API_KEY
        )

    )


    return client



# ------------------------------------------------
# Create collection
# ------------------------------------------------

def create_collection(client):


    if client.collections.exists(
        COLLECTION_NAME
    ):

        print(
            "Deleting old collection..."
        )

        client.collections.delete(
            COLLECTION_NAME
        )


    client.collections.create(

        name=COLLECTION_NAME,


        vector_config=
        wvc.config.Configure.Vectors.self_provided(),


        properties=[

            wvc.config.Property(

                name="text",

                data_type=
                wvc.config.DataType.TEXT

            )

        ]

    )


    print(
        "Collection created"
    )


    return client.collections.get(
        COLLECTION_NAME
    )



# ------------------------------------------------
# Upload vectors
# ------------------------------------------------

def upload_chunks(
    collection,
    chunks
):


    with collection.batch.dynamic() as batch:


        for chunk in tqdm(
            chunks,
            desc="Embedding + Uploading"
        ):


            vector=create_embedding(
                chunk
            )


            batch.add_object(

                properties={

                    "text":chunk

                },


                vector=vector

            )



# ------------------------------------------------
# Main
# ------------------------------------------------

def main():

    print(
        "Loading document..."
    )


    text=load_document()


    chunks=chunk_text(text)


    print(
        "Created chunks:",
        len(chunks)
    )


    client=connect_weaviate()


    collection=create_collection(
        client
    )


    upload_chunks(
        collection,
        chunks
    )


    print(
        "RAG database ready!"
    )


    client.close()



if __name__=="__main__":

    main()