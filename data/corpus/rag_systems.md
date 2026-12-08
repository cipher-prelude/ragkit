# Retrieval Augmented Generation

Retrieval augmented generation, or RAG, grounds a language model's answer in documents
retrieved at query time instead of relying only on the model's parameters. A RAG pipeline
first splits documents into chunks, then converts each chunk into an embedding vector that
is stored in a vector store.

At query time the question is embedded and the most similar chunks are retrieved using
cosine similarity between the query vector and the stored chunk vectors. The retrieved
context is passed to the model, which is instructed to answer only from that context.

Grounding answers in retrieved context reduces hallucination, because the model is
discouraged from inventing facts that are not supported by the provided passages.
Citations link each answer back to the specific chunk it was drawn from, so claims
can be audited against the source.
