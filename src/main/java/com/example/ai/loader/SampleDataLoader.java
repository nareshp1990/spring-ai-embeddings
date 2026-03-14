package com.example.ai.loader;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.document.Document;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.boot.ApplicationArguments;
import org.springframework.boot.ApplicationRunner;
import org.springframework.stereotype.Component;

import java.util.List;
import java.util.Map;

/**
 * Loads sample documents into ChromaDB on application startup.
 * These documents are used for similarity search and RAG demonstrations.
 */
@Component
@RequiredArgsConstructor
@Slf4j
public class SampleDataLoader implements ApplicationRunner {

    private final VectorStore vectorStore;

    @Override
    public void run(ApplicationArguments args) {
        log.info("Loading sample documents into ChromaDB vector store...");

        List<Document> documents = List.of(
                // Programming languages
                new Document("Java is a statically typed, object-oriented programming language developed by Sun Microsystems. "
                        + "It follows the principle of 'Write Once, Run Anywhere' using the JVM.",
                        Map.of("category", "programming", "topic", "java")),

                new Document("Python is a dynamically typed, interpreted programming language known for its simplicity and readability. "
                        + "It is widely used in data science, machine learning, and web development.",
                        Map.of("category", "programming", "topic", "python")),

                new Document("JavaScript is a dynamic scripting language primarily used for web development. "
                        + "It runs in browsers and on servers via Node.js.",
                        Map.of("category", "programming", "topic", "javascript")),

                // Spring Framework
                new Document("Spring Boot is an opinionated framework that simplifies Spring application development. "
                        + "It provides auto-configuration, embedded servers, and production-ready features.",
                        Map.of("category", "framework", "topic", "spring-boot")),

                new Document("Spring AI is a framework that brings AI capabilities to Spring applications. "
                        + "It provides abstractions for chat models, embedding models, vector stores, and RAG patterns.",
                        Map.of("category", "framework", "topic", "spring-ai")),

                // AI/ML concepts
                new Document("Embeddings are numerical vector representations of text that capture semantic meaning. "
                        + "Similar texts produce vectors that are close together in the vector space.",
                        Map.of("category", "ai-concept", "topic", "embeddings")),

                new Document("Retrieval Augmented Generation (RAG) combines information retrieval with text generation. "
                        + "It retrieves relevant documents using embeddings and provides them as context to an LLM.",
                        Map.of("category", "ai-concept", "topic", "rag")),

                new Document("A vector database stores high-dimensional vectors and supports efficient similarity search. "
                        + "ChromaDB, Pinecone, and Weaviate are popular vector databases.",
                        Map.of("category", "ai-concept", "topic", "vector-database")),

                // Food (unrelated topic for contrast in similarity comparisons)
                new Document("Italian pizza originated in Naples and traditionally features a thin crust topped with "
                        + "tomato sauce, mozzarella cheese, and fresh basil.",
                        Map.of("category", "food", "topic", "pizza")),

                new Document("Sushi is a Japanese dish consisting of vinegared rice combined with various ingredients "
                        + "including raw fish, vegetables, and seaweed.",
                        Map.of("category", "food", "topic", "sushi"))
        );

        vectorStore.add(documents);
        log.info("Successfully loaded {} sample documents into ChromaDB", documents.size());
    }
}
