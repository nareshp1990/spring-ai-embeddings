package com.example.ai.config;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.SimpleLoggerAdvisor;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.ai.chat.client.advisor.vectorstore.QuestionAnswerAdvisor;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class AiConfig {

    /**
     * Provide Jackson 2.x ObjectMapper bean required by Spring AI Chroma auto-configuration.
     * Spring Boot 4.x uses Jackson 3.x (tools.jackson) by default, but Spring AI 2.0.0-M2
     * still depends on Jackson 2.x (com.fasterxml.jackson).
     */
    @Bean
    public ObjectMapper objectMapper() {
        return new ObjectMapper();
    }

    /**
     * ChatClient with SimpleLoggerAdvisor for observability.
     * SimpleLoggerAdvisor logs request/response details before and after each LLM call.
     */
    @Bean
    public ChatClient chatClient(ChatClient.Builder builder, VectorStore vectorStore) {
        return builder
                .defaultAdvisors(
                        new SimpleLoggerAdvisor(),
                        QuestionAnswerAdvisor.builder(vectorStore).build()
                )
                .build();
    }
}
