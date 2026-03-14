package com.example.ai.controller;

import com.example.ai.service.EmbeddingService;
import lombok.RequiredArgsConstructor;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/embeddings")
@RequiredArgsConstructor
public class EmbeddingController {

    private final EmbeddingService embeddingService;
    private final ChatClient chatClient;

    /**
     * Example 1: Embed a single text.
     * GET /api/embeddings/single?text=Hello world
     */
    @GetMapping("/single")
    public Map<String, Object> embedSingle(@RequestParam String text) {
        return embeddingService.embedSingleText(text);
    }

    /**
     * Example 2: Batch embed multiple texts.
     * POST /api/embeddings/batch
     * Body: ["text1", "text2", "text3"]
     */
    @PostMapping("/batch")
    public Map<String, Object> embedBatch(@RequestBody List<String> texts) {
        return embeddingService.embedBatch(texts);
    }

    /**
     * Example 3: Full EmbeddingRequest/EmbeddingResponse usage.
     * POST /api/embeddings/full-response
     * Body: ["text1", "text2"]
     */
    @PostMapping("/full-response")
    public Map<String, Object> embedFullResponse(@RequestBody List<String> texts) {
        return embeddingService.embedWithFullResponse(texts);
    }

    /**
     * Example 4: Compute cosine similarity between two texts.
     * GET /api/embeddings/similarity?text1=cat&text2=dog
     */
    @GetMapping("/similarity")
    public Map<String, Object> similarity(@RequestParam String text1, @RequestParam String text2) {
        return embeddingService.computeSimilarity(text1, text2);
    }

    /**
     * Example 5: Compare multiple texts pairwise for semantic grouping.
     * POST /api/embeddings/compare
     * Body: ["Java is a programming language", "Python is used for coding", "I love pizza"]
     */
    @PostMapping("/compare")
    public Map<String, Object> compare(@RequestBody List<String> texts) {
        return embeddingService.compareSemantically(texts);
    }

    /**
     * Example 6: Store documents in ChromaDB vector store.
     * POST /api/embeddings/documents
     * Body: [{"content": "...", "category": "...", "source": "..."}]
     */
    @PostMapping("/documents")
    public Map<String, Object> storeDocuments(@RequestBody List<Map<String, String>> docs) {
        return embeddingService.storeDocuments(docs);
    }

    /**
     * Example 7: Search similar documents from ChromaDB.
     * GET /api/embeddings/search?query=programming&topK=3
     */
    @GetMapping("/search")
    public Map<String, Object> search(@RequestParam String query,
                                      @RequestParam(defaultValue = "3") int topK) {
        return embeddingService.searchSimilarDocuments(query, topK);
    }

    /**
     * Example 8: Get embedding model info (dimensions, type).
     * GET /api/embeddings/model-info
     */
    @GetMapping("/model-info")
    public Map<String, Object> modelInfo() {
        return embeddingService.getModelInfo();
    }

    /**
     * Example 9: RAG - Ask a question using vector store context + LLM.
     * The QuestionAnswerAdvisor automatically retrieves relevant documents
     * from ChromaDB and includes them as context for the LLM.
     * GET /api/embeddings/rag?question=What is Spring?
     */
    @GetMapping("/rag")
    public Map<String, Object> rag(@RequestParam String question) {
        String answer = chatClient.prompt()
                .user(question)
                .call()
                .content();

        Map<String, Object> result = new java.util.LinkedHashMap<>();
        result.put("question", question);
        result.put("answer", answer);
        return result;
    }
}
