# Retrieval-Augmented Generation: A Short Primer

## What is RAG
Retrieval-Augmented Generation, or RAG, is a technique that gives a large language model access to external knowledge at answer time. Instead of relying only on what the model memorised during training, the system first retrieves relevant passages from a document collection and then asks the model to answer using those passages. This reduces hallucinations and lets teams update knowledge without retraining the model.

## Chunking
Documents are split into chunks before they are embedded. A common choice is 800 to 1,200 tokens per chunk with 10 to 15 percent overlap between neighbouring chunks. The overlap keeps sentences that fall on a boundary from losing their context. Each chunk is stored together with metadata such as the source, the title, the section and its position so that answers can cite where the information came from.

## Embeddings and vector databases
An embedding model turns each chunk into a dense vector, for example a list of 1,024 numbers. Chunks with similar meaning end up close together in vector space. A vector database such as Qdrant, Pinecone or Weaviate stores these vectors and can quickly find the nearest neighbours of a query vector using cosine similarity.

## Retrieval with MMR
The query is embedded with the same model and the database returns the top-k closest chunks. Maximal Marginal Relevance, called MMR, then re-selects from these candidates so that the final set is both relevant to the query and diverse. MMR penalises chunks that are near duplicates of ones already chosen, which avoids filling the prompt with repeated text.

## Reranking
A reranker is a cross-encoder model that reads the query and each candidate chunk together and produces a relevance score. It is slower than vector search but much more accurate, so it is applied only to the shortlist from the retriever. After reranking, only the top few chunks, typically four or five, are passed to the language model.

## Grounded answers and citations
The language model is told to answer only from the numbered passages and to add inline citations such as [1] or [2] that map to the source snippets shown under the answer. If the passages do not contain the answer, the system should say so instead of guessing. This no-answer behaviour is an important safeguard against made-up responses.
