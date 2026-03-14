# Spring AI Embeddings - Complete Reference Guide

A hands-on Spring Boot application demonstrating **Embeddings** concepts using Spring AI, Docker Model Runner (OpenAI-compatible local API), and ChromaDB as a vector store.

---

## Table of Contents

1. [What Are Embeddings?](#what-are-embeddings)
2. [Architecture Overview](#architecture-overview)
3. [Tech Stack](#tech-stack)
4. [Setup & Configuration](#setup--configuration)
5. [Spring AI Embedding API Reference](#spring-ai-embedding-api-reference)
6. [Example Workflows (9 REST Endpoints)](#example-workflows)
7. [Logger Advisor (Observability)](#logger-advisor-observability)
8. [Troubleshooting](#troubleshooting)
9. [Key Learnings](#key-learnings)

---

## What Are Embeddings?

Embeddings are **numerical vector representations** of text (or images/videos) that capture semantic meaning. They convert text into arrays of floating-point numbers (vectors), where:

- **Similar texts** produce vectors that are **close together** in vector space
- **Dissimilar texts** produce vectors that are **far apart**
- The **distance** between vectors measures semantic similarity

### Why Do Embeddings Matter?

| Use Case | How Embeddings Help |
|---|---|
| **Semantic Search** | Find documents by meaning, not just keyword matching |
| **Text Classification** | Group similar texts automatically |
| **Recommendations** | Suggest related content based on similarity |
| **RAG (Retrieval Augmented Generation)** | Retrieve relevant context for LLM answers |

### How It Works

```
"Java is a programming language" → [0.023, 0.032, 0.016, -0.040, ...] (1024 dimensions)
"Python is used for coding"      → [0.019, 0.028, 0.012, -0.035, ...] (1024 dimensions)
"I love eating pizza"            → [-0.015, 0.008, 0.042, 0.027, ...] (1024 dimensions)

Cosine Similarity:
  Java ↔ Python = 0.687  (related — both about programming)
  Java ↔ Pizza  = 0.408  (unrelated — different topics)
```

---

## Architecture Overview

```
┌─────────────┐     ┌──────────────────────┐     ┌─────────────────────┐
│  REST API   │────▶│  Spring AI Framework  │────▶│  Docker Model Runner│
│  (8080)     │     │                      │     │  (12434)            │
│             │     │  EmbeddingModel      │     │                     │
│  9 Endpoints│     │  ChatClient          │     │  mxbai-embed-large  │
│             │     │  VectorStore         │     │  llama3.2           │
│             │     │  SimpleLoggerAdvisor  │     │                     │
└─────────────┘     └──────────┬───────────┘     └─────────────────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │     ChromaDB         │
                    │     (8000)           │
                    │                      │
                    │  Vector Storage      │
                    │  Similarity Search   │
                    └──────────────────────┘
```

---

## Tech Stack

| Component | Version | Purpose |
|---|---|---|
| Spring Boot | 4.0.3 | Application framework |
| Spring AI | 2.0.0-M2 | AI abstractions (embedding, chat, vector store) |
| Java | 21 | Runtime |
| Docker Model Runner | Local | OpenAI-compatible API for local models |
| mxbai-embed-large | Latest | Embedding model (1024 dimensions) |
| Llama 3.2 | Latest | Chat/LLM model |
| ChromaDB | Local (port 8000) | Vector database |

---

## Setup & Configuration

### Prerequisites

1. **Docker Desktop** with Model Runner enabled
2. **ChromaDB** running on port 8000
3. **Java 21**

### Step 1: Pull Models in Docker Model Runner

```bash
docker model pull ai/llama3.2
docker model pull ai/mxbai-embed-large
```

Verify models are available:
```bash
curl http://localhost:12434/engines/v1/models
```

### Step 2: Verify ChromaDB

```bash
curl http://localhost:8000/api/v2/heartbeat
# Expected: {"nanosecond heartbeat": ...}
```

### Step 3: Application Configuration

**`application.yaml`** — key configuration explained:

```yaml
spring:
  ai:
    openai:
      # Docker Model Runner exposes an OpenAI-compatible API
      # Spring AI appends /v1/chat/completions or /v1/embeddings to this base-url
      base-url: http://localhost:12434/engines
      api-key: no-key-needed          # Local models, no API key required

      chat:
        options:
          model: ai/llama3.2:latest    # Chat model for RAG responses

      embedding:
        options:
          model: docker.io/ai/mxbai-embed-large:latest  # Embedding model (1024-dim)

    vectorstore:
      chroma:
        collection-name: spring-ai-embeddings
        initialize-schema: true        # Auto-create collection if not exists
        client:
          host: http://localhost
          port: 8000
          username: naresh
          password: naresh

logging:
  level:
    org.springframework.ai: DEBUG      # Enable debug logs for Spring AI
```

**Important URLs formed by Spring AI:**
- Embeddings: `http://localhost:12434/engines/v1/embeddings`
- Chat: `http://localhost:12434/engines/v1/chat/completions`

### Step 4: Run the Application

```bash
./mvnw spring-boot:run
```

On startup, `SampleDataLoader` automatically loads 10 sample documents into ChromaDB covering programming languages, frameworks, AI concepts, and food topics.

---

## Spring AI Embedding API Reference

### Core Interface: `EmbeddingModel`

```java
public interface EmbeddingModel extends Model<EmbeddingRequest, EmbeddingResponse> {

    // Primary method — full control with request/response objects
    EmbeddingResponse call(EmbeddingRequest request);

    // Convenience: embed a single string
    float[] embed(String text);

    // Convenience: embed a Document object
    float[] embed(Document document);

    // Convenience: batch embed multiple strings
    List<float[]> embed(List<String> texts);

    // Convenience: batch embed with full response metadata
    EmbeddingResponse embedForResponse(List<String> texts);

    // Get the vector dimensionality of this model
    int dimensions();
}
```

### Request/Response Classes

| Class | Purpose |
|---|---|
| `EmbeddingRequest` | Wraps input texts + options for the `call()` method |
| `EmbeddingResponse` | Contains list of `Embedding` results + metadata |
| `Embedding` | Single result: `float[] embedding`, `int index`, metadata |
| `EmbeddingOptions` | Model-specific options (model name, dimensions, etc.) |

### Vector Store Integration

```java
// Store documents (auto-embeds using EmbeddingModel)
vectorStore.add(List<Document> documents);

// Search by semantic similarity
List<Document> results = vectorStore.similaritySearch(
    SearchRequest.builder()
        .query("search text")
        .topK(5)
        .build()
);
```

---

## Example Workflows

### Example 1: Single Text Embedding

Converts a single text into a 1024-dimensional vector.

```bash
curl 'http://localhost:8080/api/embeddings/single?text=Hello%20world'
```

```json
{
  "text": "Hello world",
  "vectorDimensions": 1024,
  "vectorPreview": [0.022, 0.032, 0.016, -0.040, ...],
  "fullVectorSize": 1024
}
```

**Spring AI code:**
```java
float[] vector = embeddingModel.embed("Hello world");
// Returns: float[1024] — the numerical vector representation
```

---

### Example 2: Batch Embedding

Embed multiple texts in a single API call for efficiency.

```bash
curl -X POST 'http://localhost:8080/api/embeddings/batch' \
  -H 'Content-Type: application/json' \
  -d '["Hello", "World", "Spring AI"]'
```

**Spring AI code:**
```java
List<float[]> vectors = embeddingModel.embed(List.of("Hello", "World", "Spring AI"));
```

---

### Example 3: Full EmbeddingRequest/EmbeddingResponse

Access complete metadata including token usage and model info.

```bash
curl -X POST 'http://localhost:8080/api/embeddings/full-response' \
  -H 'Content-Type: application/json' \
  -d '["Embeddings are vectors", "Spring Boot is great"]'
```

```json
{
  "results": [
    { "index": 0, "dimensions": 1024, "vectorPreview": [...] },
    { "index": 1, "dimensions": 1024, "vectorPreview": [...] }
  ],
  "metadata": {
    "model": "docker.io/ai/mxbai-embed-large:latest",
    "usage": { "promptTokens": 14, "totalTokens": 14 }
  }
}
```

**Spring AI code:**
```java
EmbeddingRequest request = new EmbeddingRequest(texts, OpenAiEmbeddingOptions.builder().build());
EmbeddingResponse response = embeddingModel.call(request);

response.getResults();   // List<Embedding> — individual vectors
response.getMetadata();  // Token usage, model name, etc.
```

---

### Example 4: Cosine Similarity Between Two Texts

Demonstrates how embeddings capture semantic relationships.

```bash
curl 'http://localhost:8080/api/embeddings/similarity?text1=Java%20is%20a%20programming%20language&text2=Python%20is%20used%20for%20coding'
```

```json
{
  "text1": "Java is a programming language",
  "text2": "Python is used for coding",
  "cosineSimilarity": 0.687,
  "interpretation": "Somewhat similar (loosely related)",
  "vectorDimensions": 1024
}
```

**Cosine similarity formula:** Measures the angle between two vectors (1.0 = identical, 0.0 = orthogonal, -1.0 = opposite).

---

### Example 5: Pairwise Semantic Comparison

Compare multiple texts to visualize semantic grouping.

```bash
curl -X POST 'http://localhost:8080/api/embeddings/compare' \
  -H 'Content-Type: application/json' \
  -d '["Java is a programming language", "Python is used for coding", "I love eating pizza", "Machine learning uses embeddings"]'
```

```json
{
  "totalTexts": 4,
  "totalComparisons": 6,
  "comparisons": [
    { "text1": "Java...", "text2": "Python...", "similarity": 0.687 },
    { "text1": "Java...", "text2": "pizza...",  "similarity": 0.408 },
    { "text1": "Java...", "text2": "ML...",     "similarity": 0.508 },
    { "text1": "Python...", "text2": "pizza...",  "similarity": 0.348 },
    { "text1": "Python...", "text2": "ML...",     "similarity": 0.532 },
    { "text1": "pizza...", "text2": "ML...",     "similarity": 0.305 }
  ]
}
```

**Observation:** Programming-related texts cluster together (0.5-0.7), while food vs. tech texts score low (0.3-0.4).

---

### Example 6: Store Documents in ChromaDB

Store documents with metadata — Spring AI automatically generates embeddings.

```bash
curl -X POST 'http://localhost:8080/api/embeddings/documents' \
  -H 'Content-Type: application/json' \
  -d '[
    {"content": "Docker containers package apps with dependencies", "category": "devops", "source": "manual"},
    {"content": "Kubernetes orchestrates containers at scale", "category": "devops", "source": "manual"}
  ]'
```

**Spring AI code:**
```java
Document doc = new Document("text content");
doc.getMetadata().put("category", "devops");
vectorStore.add(List.of(doc));
// Spring AI: text → EmbeddingModel → vector → ChromaDB storage
```

---

### Example 7: Similarity Search in ChromaDB

Find documents semantically similar to a query.

```bash
curl 'http://localhost:8080/api/embeddings/search?query=What%20is%20Spring%20AI&topK=3'
```

```json
{
  "query": "What is Spring AI",
  "topK": 3,
  "matches": [
    { "content": "Spring AI is a framework...", "metadata": { "distance": 0.133 } },
    { "content": "Spring Boot is an opinionated...", "metadata": { "distance": 0.338 } },
    { "content": "Java is a statically typed...", "metadata": { "distance": 0.495 } }
  ]
}
```

**Spring AI code:**
```java
List<Document> results = vectorStore.similaritySearch(
    SearchRequest.builder().query("What is Spring AI").topK(3).build()
);
```

---

### Example 8: Embedding Model Info

Get model dimensions and type.

```bash
curl 'http://localhost:8080/api/embeddings/model-info'
```

```json
{
  "embeddingDimensions": 1024,
  "modelType": "OpenAiEmbeddingModel"
}
```

---

### Example 9: RAG (Retrieval Augmented Generation)

Combines vector search + LLM chat. The `QuestionAnswerAdvisor` automatically:
1. Embeds the user's question
2. Searches ChromaDB for similar documents
3. Injects those documents as context into the LLM prompt
4. Returns the LLM's augmented answer

```bash
curl 'http://localhost:8080/api/embeddings/rag?question=What%20are%20embeddings%20and%20how%20are%20they%20used'
```

```json
{
  "question": "What are embeddings and how are they used",
  "answer": "Embeddings are numerical vector representations of text that capture
             semantic meaning. They are used in RAG patterns where relevant documents
             are retrieved using embeddings and provided as context to an LLM..."
}
```

**Spring AI code:**
```java
ChatClient chatClient = ChatClient.builder(chatModel)
    .defaultAdvisors(
        new SimpleLoggerAdvisor(),
        QuestionAnswerAdvisor.builder(vectorStore).build()
    )
    .build();

String answer = chatClient.prompt().user("What are embeddings?").call().content();
```

---

## Logger Advisor (Observability)

### SimpleLoggerAdvisor

Spring AI's built-in `SimpleLoggerAdvisor` logs request and response details before and after each LLM call.

**Configuration in `AiConfig.java`:**
```java
@Bean
public ChatClient chatClient(ChatClient.Builder builder, VectorStore vectorStore) {
    return builder
            .defaultAdvisors(
                    new SimpleLoggerAdvisor(),                           // Logs before & after LLM calls
                    QuestionAnswerAdvisor.builder(vectorStore).build()   // RAG advisor
            )
            .build();
}
```

**What gets logged (at DEBUG level):**

```
DEBUG SimpleLoggerAdvisor : request: ChatClientRequest[prompt=Prompt{messages=[
    UserMessage{content='What are embeddings...
    Context: Spring AI is a framework...'}]}]

DEBUG SimpleLoggerAdvisor : response: {
    "result": { "output": { "text": "Embeddings are..." } },
    "metadata": { "model": "ai/llama3.2:latest", "usage": {...} }
}
```

**Enable in `application.yaml`:**
```yaml
logging:
  level:
    org.springframework.ai: DEBUG
```

### Advisor Chain Order

Advisors execute in the order they are added:
1. `SimpleLoggerAdvisor` — logs the raw request
2. `QuestionAnswerAdvisor` — augments the prompt with vector store context
3. LLM call happens
4. `QuestionAnswerAdvisor` — processes the response
5. `SimpleLoggerAdvisor` — logs the final response

---

## Troubleshooting

### Issue: `ObjectMapper` bean not found

**Error:** `Parameter 3 of method chromaApi required a bean of type 'com.fasterxml.jackson.databind.ObjectMapper'`

**Cause:** Spring Boot 4.x uses Jackson 3.x (`tools.jackson` package), but Spring AI 2.0.0-M2's Chroma auto-configuration still depends on Jackson 2.x (`com.fasterxml.jackson`).

**Fix:** Provide a Jackson 2.x `ObjectMapper` bean manually:
```java
@Bean
public ObjectMapper objectMapper() {
    return new ObjectMapper();
}
```

Also add `spring-boot-starter-json` to `pom.xml`:
```xml
<dependency>
    <groupId>org.springframework.boot</groupId>
    <artifactId>spring-boot-starter-json</artifactId>
</dependency>
```

### Issue: Docker Model Runner connection refused

Ensure Docker Desktop is running with Model Runner enabled:
```bash
curl http://localhost:12434/engines/v1/models
```

### Issue: ChromaDB authentication fails

Verify ChromaDB is running and credentials are correct:
```bash
curl http://localhost:8000/api/v2/heartbeat
```

### Issue: Netty DNS warning on macOS

```
Unable to load io.netty.resolver.dns.macos.MacOSDnsServerAddressStreamProvider
```

This is a harmless warning. The application falls back to system DNS defaults.

---

## Key Learnings

### 1. Embeddings Transform Text into Math
Text is converted to high-dimensional vectors (1024 dimensions with mxbai-embed-large). These vectors encode semantic meaning, making text computable.

### 2. Similarity is Distance in Vector Space
Cosine similarity measures how close two vectors are:
- **> 0.7** → Strongly related
- **0.5 - 0.7** → Somewhat related
- **< 0.3** → Unrelated

### 3. Spring AI's EmbeddingModel is Provider-Agnostic
The same `EmbeddingModel` interface works with OpenAI, Ollama, Azure, local models, etc. Switching providers requires only configuration changes.

### 4. Vector Stores Bridge Embeddings and Search
`VectorStore.add()` automatically embeds documents and stores them. `similaritySearch()` embeds the query and finds nearest neighbors. Spring AI handles all the plumbing.

### 5. RAG = Embeddings + Vector Search + LLM
The `QuestionAnswerAdvisor` automates the full RAG pipeline:
- Query embedding → vector search → context injection → LLM response.

### 6. Batch Operations are More Efficient
`embeddingModel.embed(List<String>)` sends one API call instead of N separate calls.

### 7. EmbeddingResponse Contains Rich Metadata
The `call()` method returns token usage, model info, and per-embedding metadata — useful for monitoring and cost tracking.

### 8. SimpleLoggerAdvisor Provides Easy Observability
Adding `new SimpleLoggerAdvisor()` to the advisor chain gives full visibility into what goes in/out of the LLM without custom code.

---

## Project Structure

```
src/main/java/com/example/ai/
├── SpringAiEmbeddingsApplication.java    # Entry point
├── config/
│   └── AiConfig.java                     # ChatClient + advisors + ObjectMapper bean
├── controller/
│   └── EmbeddingController.java          # 9 REST endpoints
├── loader/
│   └── SampleDataLoader.java             # Loads 10 sample docs on startup
└── service/
    └── EmbeddingService.java             # Embedding operations + similarity logic
```
