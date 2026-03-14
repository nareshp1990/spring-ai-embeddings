package com.example.ai.service;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.ai.openai.OpenAiEmbeddingOptions;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.stereotype.Service;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@Service
@RequiredArgsConstructor
@Slf4j
public class EmbeddingService {

    private final EmbeddingModel embeddingModel;
    private final VectorStore vectorStore;

    /**
     * Example 1: Embed a single text and return the vector with metadata.
     */
    public Map<String, Object> embedSingleText(String text) {
        log.info("Embedding single text: '{}'", text);

        float[] vector = embeddingModel.embed(text);

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("text", text);
        result.put("vectorDimensions", vector.length);
        result.put("vectorPreview", Arrays.copyOf(vector, Math.min(10, vector.length)));
        result.put("fullVectorSize", vector.length);
        return result;
    }

    /**
     * Example 2: Batch embed multiple texts at once.
     */
    public Map<String, Object> embedBatch(List<String> texts) {
        log.info("Batch embedding {} texts", texts.size());

        List<float[]> vectors = embeddingModel.embed(texts);

        List<Map<String, Object>> embeddings = new java.util.ArrayList<>();
        for (int i = 0; i < texts.size(); i++) {
            Map<String, Object> entry = new LinkedHashMap<>();
            entry.put("text", texts.get(i));
            entry.put("dimensions", vectors.get(i).length);
            entry.put("vectorPreview", Arrays.copyOf(vectors.get(i), Math.min(5, vectors.get(i).length)));
            embeddings.add(entry);
        }

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("totalTexts", texts.size());
        result.put("embeddings", embeddings);
        return result;
    }

    /**
     * Example 3: Use EmbeddingRequest/EmbeddingResponse for full control.
     * Demonstrates the core call() method with metadata access.
     */
    public Map<String, Object> embedWithFullResponse(List<String> texts) {
        log.info("Embedding with full response for {} texts", texts.size());

        EmbeddingRequest request = new EmbeddingRequest(texts, OpenAiEmbeddingOptions.builder().build());
        EmbeddingResponse response = embeddingModel.call(request);

        List<Map<String, Object>> results = response.getResults().stream()
                .map(embedding -> {
                    Map<String, Object> entry = new LinkedHashMap<>();
                    entry.put("index", embedding.getIndex());
                    entry.put("dimensions", embedding.getOutput().length);
                    entry.put("vectorPreview", Arrays.copyOf(embedding.getOutput(), Math.min(5, embedding.getOutput().length)));
                    return entry;
                })
                .toList();

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("results", results);
        result.put("metadata", response.getMetadata());
        return result;
    }

    /**
     * Example 4: Compute cosine similarity between two texts.
     * Shows how embeddings capture semantic meaning.
     */
    public Map<String, Object> computeSimilarity(String text1, String text2) {
        log.info("Computing similarity between '{}' and '{}'", text1, text2);

        float[] vec1 = embeddingModel.embed(text1);
        float[] vec2 = embeddingModel.embed(text2);

        double similarity = cosineSimilarity(vec1, vec2);

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("text1", text1);
        result.put("text2", text2);
        result.put("cosineSimilarity", similarity);
        result.put("interpretation", interpretSimilarity(similarity));
        result.put("vectorDimensions", vec1.length);
        return result;
    }

    /**
     * Example 5: Compare multiple texts pairwise to show semantic grouping.
     */
    public Map<String, Object> compareSemantically(List<String> texts) {
        log.info("Comparing {} texts semantically", texts.size());

        List<float[]> vectors = embeddingModel.embed(texts);

        List<Map<String, Object>> comparisons = new java.util.ArrayList<>();
        for (int i = 0; i < texts.size(); i++) {
            for (int j = i + 1; j < texts.size(); j++) {
                double similarity = cosineSimilarity(vectors.get(i), vectors.get(j));
                Map<String, Object> comparison = new LinkedHashMap<>();
                comparison.put("text1", texts.get(i));
                comparison.put("text2", texts.get(j));
                comparison.put("similarity", Math.round(similarity * 10000.0) / 10000.0);
                comparisons.add(comparison);
            }
        }

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("totalTexts", texts.size());
        result.put("totalComparisons", comparisons.size());
        result.put("comparisons", comparisons);
        return result;
    }

    /**
     * Example 6: Store documents with metadata in ChromaDB vector store.
     */
    public Map<String, Object> storeDocuments(List<Map<String, String>> docs) {
        log.info("Storing {} documents in vector store", docs.size());

        List<Document> documents = docs.stream()
                .map(doc -> {
                    Document document = new Document(doc.get("content"));
                    if (doc.containsKey("category")) {
                        document.getMetadata().put("category", doc.get("category"));
                    }
                    if (doc.containsKey("source")) {
                        document.getMetadata().put("source", doc.get("source"));
                    }
                    return document;
                })
                .toList();

        vectorStore.add(documents);

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("storedCount", documents.size());
        result.put("documentIds", documents.stream().map(Document::getId).toList());
        result.put("message", "Documents embedded and stored in ChromaDB successfully");
        return result;
    }

    /**
     * Example 7: Search for similar documents using natural language query.
     */
    public Map<String, Object> searchSimilarDocuments(String query, int topK) {
        log.info("Searching for documents similar to: '{}' (topK={})", query, topK);

        List<Document> results = vectorStore.similaritySearch(
                SearchRequest.builder()
                        .query(query)
                        .topK(topK)
                        .build()
        );

        List<Map<String, Object>> matches = results.stream()
                .map(doc -> {
                    Map<String, Object> match = new LinkedHashMap<>();
                    match.put("content", doc.getText());
                    match.put("metadata", doc.getMetadata());
                    match.put("id", doc.getId());
                    return match;
                })
                .toList();

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("query", query);
        result.put("topK", topK);
        result.put("matchCount", matches.size());
        result.put("matches", matches);
        return result;
    }

    /**
     * Example 8: Get embedding model dimensions.
     */
    public Map<String, Object> getModelInfo() {
        int dimensions = embeddingModel.dimensions();
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("embeddingDimensions", dimensions);
        result.put("modelType", embeddingModel.getClass().getSimpleName());
        return result;
    }

    // --- Utility methods ---

    private double cosineSimilarity(float[] vec1, float[] vec2) {
        double dotProduct = 0.0;
        double norm1 = 0.0;
        double norm2 = 0.0;
        for (int i = 0; i < vec1.length; i++) {
            dotProduct += vec1[i] * vec2[i];
            norm1 += vec1[i] * vec1[i];
            norm2 += vec2[i] * vec2[i];
        }
        return dotProduct / (Math.sqrt(norm1) * Math.sqrt(norm2));
    }

    private String interpretSimilarity(double similarity) {
        if (similarity > 0.9) return "Very similar (nearly identical meaning)";
        if (similarity > 0.7) return "Similar (related meaning)";
        if (similarity > 0.5) return "Somewhat similar (loosely related)";
        if (similarity > 0.3) return "Slightly similar (weak relationship)";
        return "Not similar (different topics)";
    }
}
