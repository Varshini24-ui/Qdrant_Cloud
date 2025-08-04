# Qdrant Document Manager (qdrant.py)
This module provides a complete document ingestion, vectorization, storage, search, and management pipeline using the Qdrant vector database and SentenceTransformer embeddings.

It supports multiple file formats (PDF, DOCX, TXT, CSV, JSON) and enables interactive CLI-based document operations like:
 Storage
 Semantic search
 Update & Delete
 Collection Info
 Metadata-based filtering

#  Key Features
 Supports PDF, DOCX, TXT, CSV, JSON
 Automatically chunks large text into 500-token segments
 Embeds using all-MiniLM-L6-v2 from Sentence Transformers
 Inserts embeddings as vectors into Qdrant
 Metadata included: source, file_type, page, row_number, etc.
 Interactive CLI for document search/update/delete
 Uses .env file for Qdrant URL and API key management

 # Motivation
Traditional keyword-based search engines are limited in understanding the context or semantic meaning of a query. This system aims to bridge that gap by leveraging dense embeddings and vector similarity search, making it ideal for:
Retrieval-Augmented Generation (RAG) pipelines
Internal document search engines
Legal, academic, and knowledge-base indexing
Multiformat document ingestion and retrieval systems

# Document Chunking & Processing
The system preprocesses various formats:

| Format | Chunking Strategy        |
| ------ | ------------------------ |
| PDF    | Page-wise & token-based  |
| DOCX   | Paragraph & Table-wise   |
| TXT    | Word-based windowing     |
| CSV    | Row-wise stringification |
| JSON   | Key-path flattening      |


# Internals
Embeddings: all-MiniLM-L6-v2 via sentence-transformers
Distance Metric: cosine
Chunking: Word-wise 500-token segmentation
Document ID: Random UUID4
Storage: Batched with retry support
Update Support: Update vector and/or metadata
Delete Support: By document ID
Metadata Timestamping: Adds stored_at and updated_at fields
