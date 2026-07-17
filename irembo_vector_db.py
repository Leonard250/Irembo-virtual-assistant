"""
VirtualVet - Chunk Documents + Embed locally (Ollama) + Upload to Weaviate Cloud
=============================================================================

This script is fully self-contained: point it at a folder of PDFs and/or .txt
files, and it will:
  1. Extract text from every PDF/.txt file in that folder
  2. Split the text into overlapping word chunks
  3. Embed each chunk locally via Ollama
  4. Upload the chunks + vectors to Weaviate Cloud

Why local embedding + upload (not Weaviate's built-in vectorizer):
Weaviate Cloud cannot reach a vectorizer running on your local machine
(http://127.0.0.1:11434). So instead of letting Weaviate call Ollama itself,
we generate the embeddings locally and upload "bring your own vector" objects.
Weaviate Cloud then just stores + indexes them. No paid API keys needed.

IMPORTANT FIX (v2): the collection must be created with
`vector_config=Configure.Vectors.self_provided()` -- the v4 client's correct
way to say "I will supply my own vectors." An earlier version of this script
used the old v3-style `vectorizer_config=Configure.Vectorizer.none()`, which
the v4 client does not correctly honor, resulting in text being stored but
vectors silently NOT being attached. This version also defaults to wiping
and recreating the collection from scratch so old, schema-mismatched,
vector-less objects from previous broken runs don't linger.

IMPORTANT FIX (v3): connect_weaviate() now normalizes WEAVIATE_URL before
connecting. The previous version passed the raw env var straight through,
which caused:
    weaviate.exceptions.UnexpectedStatusCodeError: Meta endpoint! Unexpected
    status code: 301, with response body: None.
This 301 happens when the URL has a trailing slash, uses "http://" instead
of "https://", or has any other formatting mismatch that causes Weaviate
Cloud to redirect the request instead of answering it directly (the client
does not follow that redirect). We now strip whitespace/trailing slashes and
force "https://" so this class of bug can't recur silently. We also print
the exact URL being used, and load_dotenv() now looks in both the script's
own directory and the parent directory, in case your .env lives in the
project root instead of /data.

Requirements:
    pip install weaviate-client requests tqdm pypdf python-dotenv

Make sure Ollama is running locally and has the embedding model pulled:
    ollama pull nomic-embed-text
"""

import os
import time
import requests
import weaviate
import weaviate.classes as wvc
from tqdm import tqdm
from pypdf import PdfReader
from dotenv import load_dotenv

# ----------------------------------------------------------------------
# Load environment variables
# ----------------------------------------------------------------------
# Look for .env in the current directory first, then fall back to the
# parent directory (covers the case where you cd into /data before running
# this script but your .env lives in the project root).
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ENV_CANDIDATES = [
    os.path.join(os.getcwd(), ".env"),
    os.path.join(_SCRIPT_DIR, ".env"),
    os.path.join(_SCRIPT_DIR, "..", ".env"),
]

for _env_path in _ENV_CANDIDATES:
    if os.path.isfile(_env_path):
        load_dotenv(dotenv_path=_env_path)
        print(f"Loaded environment variables from: {_env_path}")
        break
else:
    # Fall back to default behavior (in case env vars are set another way)
    load_dotenv()

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------

OLLAMA_URL = "http://127.0.0.1:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"

WEAVIATE_URL = os.environ.get("WEAVIATE_URL", "")
WEAVIATE_API_KEY = os.environ.get("WEAVIATE_API_KEY", "")

COLLECTION_NAME = "KnowledgeChunks"

BATCH_PRINT_EVERY = 25
EMBED_RETRY_ATTEMPTS = 3
EMBED_RETRY_DELAY = 2

DOCS_DIR = os.environ.get("DOCS_DIR", "./documents")

CHUNK_SIZE_WORDS = 500
CHUNK_OVERLAP_WORDS = 75

# Set to True to wipe and rebuild the collection from scratch (recommended
# the first time you run this fixed version, to clear out old broken data).
FORCE_RECREATE_COLLECTION = True


# ----------------------------------------------------------------------
# Step 1: Extract text from PDFs and split into chunks
# ----------------------------------------------------------------------

def extract_text_from_pdf(pdf_path: str) -> str:
    text_parts = []
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
    except Exception as e:
        print(f"  ⚠️  Failed to read {os.path.basename(pdf_path)}: {e}")
        return ""
    return "\n".join(text_parts)


def extract_text_from_txt(txt_path: str) -> str:
    try:
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        print(f"  ⚠️  Failed to read {os.path.basename(txt_path)}: {e}")
        return ""


def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE_WORDS,
                       overlap: int = CHUNK_OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    step = max(chunk_size - overlap, 1)

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end >= len(words):
            break
        start += step

    return chunks


def load_chunks(docs_dir: str = DOCS_DIR) -> list[dict]:
    if not os.path.isdir(docs_dir):
        raise FileNotFoundError(
            f"Documents directory '{docs_dir}' not found. Create it and add your "
            f"PDFs/.txt files, or set the DOCS_DIR environment variable."
        )

    doc_files = sorted(
        f for f in os.listdir(docs_dir)
        if f.lower().endswith(".pdf") or f.lower().endswith(".txt")
    )

    if not doc_files:
        raise FileNotFoundError(
            f"No .pdf or .txt files found in '{docs_dir}'. Add some files to that folder."
        )

    print(f"Found {len(doc_files)} document(s) in '{docs_dir}'")

    all_chunks = []
    for filename in tqdm(doc_files, desc="Extracting + chunking documents"):
        doc_path = os.path.join(docs_dir, filename)

        if filename.lower().endswith(".pdf"):
            text = extract_text_from_pdf(doc_path)
        else:
            text = extract_text_from_txt(doc_path)

        if not text.strip():
            tqdm.write(f"  ⚠️  No extractable text in {filename} (skipped)")
            continue

        chunks = split_into_chunks(text)
        for idx, chunk_text in enumerate(chunks):
            all_chunks.append({
                "text": chunk_text,
                "source": filename,
                "chunk_index": idx,
            })

        tqdm.write(f"  ✓ {filename}: {len(chunks)} chunk(s)")

    if not all_chunks:
        raise ValueError(
            "No chunks were produced. Your PDFs may be scanned images "
            "with no extractable text (would need OCR instead)."
        )

    return all_chunks


# ----------------------------------------------------------------------
# Step 2: Local embedding via Ollama
# ----------------------------------------------------------------------

def get_embedding(text: str) -> list[float]:
    last_err = None
    for attempt in range(1, EMBED_RETRY_ATTEMPTS + 1):
        try:
            response = requests.post(
                OLLAMA_URL,
                json={"model": EMBED_MODEL, "prompt": text},
                timeout=60,
            )
            response.raise_for_status()
            data = response.json()
            embedding = data.get("embedding")
            if not embedding:
                raise ValueError(f"No 'embedding' field in Ollama response: {data}")
            return embedding
        except Exception as e:
            last_err = e
            if attempt < EMBED_RETRY_ATTEMPTS:
                time.sleep(EMBED_RETRY_DELAY)
    raise RuntimeError(f"Embedding failed after {EMBED_RETRY_ATTEMPTS} attempts: {last_err}")


# ----------------------------------------------------------------------
# Step 3: Weaviate Cloud connection + collection setup (self-provided vectors)
# ----------------------------------------------------------------------

def _normalize_weaviate_url(raw_url: str) -> str:
    """
    Normalize a Weaviate Cloud URL to avoid 301 redirects on the meta
    endpoint. Handles stray whitespace, trailing slashes, and http:// vs
    https:// mismatches.
    """
    url = raw_url.strip().rstrip("/")

    if url.startswith("http://"):
        url = "https://" + url[len("http://"):]
    elif not url.startswith("https://"):
        url = "https://" + url

    return url


def connect_weaviate() -> weaviate.WeaviateClient:
    if not WEAVIATE_URL or not WEAVIATE_API_KEY:
        raise EnvironmentError(
            "Set WEAVIATE_URL and WEAVIATE_API_KEY environment variables "
            "(check that your .env file is in the right directory)."
        )

    url = _normalize_weaviate_url(WEAVIATE_URL)
    print(f"Connecting to Weaviate Cloud at: {url}")

    try:
        client = weaviate.connect_to_weaviate_cloud(
            cluster_url=url,
            auth_credentials=weaviate.auth.AuthApiKey(WEAVIATE_API_KEY),
            additional_config=wvc.init.AdditionalConfig(
                timeout=wvc.init.Timeout(init=60, query=60, insert=120)
            ),
        )
    except weaviate.exceptions.UnexpectedStatusCodeError as e:
        raise RuntimeError(
            "Failed to connect to Weaviate Cloud (got an unexpected status "
            f"code from the meta endpoint: {e}). This usually means either:\n"
            "  1. The cluster URL is stale/incorrect (sandbox clusters expire "
            "after a few days - check the WCD console for the current URL)\n"
            "  2. WEAVIATE_URL has a formatting issue (trailing slash, wrong "
            "scheme, etc. - this script already normalizes it, so double "
            "check the printed URL above matches what's in your WCD console)\n"
            "  3. A network/proxy issue on this machine is intercepting the "
            "request.\n"
            f"Original error: {e}"
        ) from e

    return client


def ensure_collection(client: weaviate.WeaviateClient, force_recreate: bool = False):
    """
    Create (or recreate) the KnowledgeChunks collection configured for
    self-provided vectors. This is the v4-correct equivalent of "no
    automatic vectorizer" -- we attach vectors ourselves at insert time.
    """
    if client.collections.exists(COLLECTION_NAME):
        if force_recreate:
            print(f"Deleting existing '{COLLECTION_NAME}' collection (clean rebuild)...")
            client.collections.delete(COLLECTION_NAME)
        else:
            print(f"Collection '{COLLECTION_NAME}' already exists, reusing it.")
            return client.collections.get(COLLECTION_NAME)

    print(f"Creating collection '{COLLECTION_NAME}' (self-provided vectors)...")
    client.collections.create(
        name=COLLECTION_NAME,
        vector_config=wvc.config.Configure.Vectors.self_provided(),
        properties=[
            wvc.config.Property(name="text", data_type=wvc.config.DataType.TEXT),
            wvc.config.Property(name="source", data_type=wvc.config.DataType.TEXT),
            wvc.config.Property(name="chunk_index", data_type=wvc.config.DataType.INT),
        ],
    )
    print("✓ Collection created.")
    return client.collections.get(COLLECTION_NAME)


# ----------------------------------------------------------------------
# Step 4: Embed + upload
# ----------------------------------------------------------------------

def embed_and_upload(collection, chunks: list[dict]):
    succeeded, failed = 0, 0
    failures = []

    with collection.batch.dynamic() as batch:
        for i, chunk in enumerate(tqdm(chunks, desc="Embedding + uploading")):
            text = chunk.get("text", "")
            if not text.strip():
                failed += 1
                failures.append((i, "empty text"))
                continue

            try:
                vector = get_embedding(text)
            except Exception as e:
                failed += 1
                failures.append((i, f"embedding error: {e}"))
                continue

            try:
                batch.add_object(
                    properties={
                        "text": text,
                        "source": chunk.get("source", "unknown"),
                        "chunk_index": chunk.get("chunk_index", i),
                    },
                    vector=vector,
                )
                succeeded += 1
            except Exception as e:
                failed += 1
                failures.append((i, f"upload error: {e}"))

            if (i + 1) % BATCH_PRINT_EVERY == 0:
                tqdm.write(f"  Progress: {i + 1}/{len(chunks)} processed")

    # Surface any batch-level failures Weaviate reported asynchronously
    if collection.batch.failed_objects:
        for fail in collection.batch.failed_objects:
            failed += 1
            failures.append((None, str(fail.message)))

    return succeeded, failed, failures


def verify_vectors(collection, sample_size: int = 5):
    """
    Sanity check: pull a few objects back and confirm they actually have
    vectors attached (not just text). This is what we were missing before.
    """
    print("\n🔍 Verifying a sample of uploaded objects have vectors attached...")
    results = collection.query.fetch_objects(limit=sample_size, include_vector=True)
    if not results.objects:
        print("  ⚠️  No objects found in collection to verify.")
        return

    for obj in results.objects:
        vec = obj.vector.get("default") if obj.vector else None
        text_preview = (obj.properties.get("text") or "")[:60]
        has_vector = bool(vec) and len(vec) > 0
        status = "✓ HAS VECTOR" if has_vector else "❌ MISSING VECTOR"
        print(f"  {status} (dim={len(vec) if vec else 0}) | text: {text_preview!r}...")



def main():
    print("=" * 70)
    print("VirtualVet - Document Chunking + Local Embedding + Weaviate Cloud Upload")
    print("=" * 70)

    print(f"\n📖 Loading + chunking documents from '{DOCS_DIR}'...")
    chunks = load_chunks()
    print(f"✓ Produced {len(chunks)} chunks total")

    print("\n🌐 Connecting to Weaviate Cloud...")
    client = connect_weaviate()

    try:
        print("\n⚙️  Setting up collection...")
        collection = ensure_collection(client, force_recreate=FORCE_RECREATE_COLLECTION)

        print(f"\n🧠 Embedding locally via Ollama ({EMBED_MODEL}) and uploading...")
        succeeded, failed, failures = embed_and_upload(collection, chunks)

        print("\n" + "=" * 70)
        print(f"✓ Uploaded {succeeded}/{len(chunks)} chunks")
        if failed:
            print(f"⚠️  {failed} chunks failed")
            print("\nFirst few failures:")
            for idx, reason in failures[:10]:
                print(f"  Chunk {idx}: {reason}")
        print("=" * 70)

        verify_vectors(collection)

    finally:
        client.close()


if __name__ == "__main__":
    main()