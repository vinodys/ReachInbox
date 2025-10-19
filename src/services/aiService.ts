import { GoogleGenAI, Type } from '@google/genai';
import { EmailDocument, AiCategory } from '../utils/types';
import { QdrantClient } from '@qdrant/qdrant-client';

const QDRANT_COLLECTION = 'product_knowledge';

export class AiService {
    private ai: GoogleGenAI;
    private qdrant: QdrantClient;

    constructor() {
        if (!process.env.GEMINI_API_KEY) {
            throw new Error("GEMINI_API_KEY not set in environment variables.");
        }
        this.ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
        // Connect to the Dockerized Qdrant instance
        this.qdrant = new QdrantClient({ host: 'localhost', port: 6333 });
        this.initializeQdrant().catch(console.error);
    }

    // Phase 6.1: Vector DB Setup and Product Data Storage (Simplified)
    private async initializeQdrant() {
        // Create collection if it doesn't exist
        const collections = await this.qdrant.getCollections();
        if (!collections.collections.some(c => c.name === QDRANT_COLLECTION)) {
            console.log(`Creating Qdrant collection '${QDRANT_COLLECTION}'...`);
            // The embedding model (models/text-embedding-004) produces 768-dimensional vectors.
            await this.qdrant.createCollection(QDRANT_COLLECTION, {
                vectors: { size: 768, distance: 'Cosine' }
            });

            // Index sample product data
            const productData = [
                "Our flagship product is the ReachInbox Onebox, an AI-powered email client.",
                "To book a meeting, please use this link: https://calendly.com/reachinbox-demo",
                "Pricing starts at $29/month for the basic plan.",
                "We support IMAP IDLE for real-time synchronization.",
            ];

            const embeddings = await this.ai.models.batchEmbedContents({
                model: 'text-embedding-004',
                requests: productData.map(text => ({ content: text }))
            });

            await this.qdrant.upsert(QDRANT_COLLECTION, {
                wait: true,
                batch: {
                    ids: productData.map((_, i) => i),
                    vectors: embeddings.embeddings.map(e => e.values),
                    payloads: productData.map(text => ({ text }))
                }
            });
            console.log("Qdrant initialized with product knowledge.");
        } else {
            console.log(`Qdrant collection '${QDRANT_COLLECTION}' already exists.`);
        }
    }

    // Phase 3: LLM Categorization Service
    public async categorizeEmail(emailBody: string): Promise<AiCategory> {
        const systemInstruction = "You are an expert email classifier. Your task is to analyze the provided email text and categorize it into one of the following labels: Interested, Meeting Booked, Not Interested, Spam, or Out of Office. If none fit, use 'Uncategorized'.";
        
        const responseSchema = {
            type: Type.OBJECT,
            properties: {
                category: {
                    type: Type.STRING,
                    enum: ["Interested", "Meeting Booked", "Not Interested", "Spam", "Out of Office", "Uncategorized"]
                }
            }
        };

        try {
            const response = await this.ai.models.generateContent({
                model: "gemini-2.5-flash",
                contents: [{ role: "user", parts: [{ text: `Categorize the following email: ${emailBody}` }] }],
                config: {
                    systemInstruction,
                    responseMimeType: "application/json",
                    responseSchema
                }
            });

            const jsonResponse = JSON.parse(response.text.trim());
            return jsonResponse.category as AiCategory;
        } catch (error) {
            console.error("AI Categorization failed:", error);
            // Graceful fallback
            return 'Uncategorized';
        }
    }

    // Phase 6: RAG Pipeline for Suggested Replies
    public async suggestReply(emailBody: string): Promise<string> {
        // Step 1 & 2: Get query vector
        const queryEmbedding = await this.ai.models.embedContent({
            model: 'text-embedding-004',
            content: emailBody
        });

        // Step 3: Vector Search
        const searchResult = await this.qdrant.search(QDRANT_COLLECTION, {
            vector: queryEmbedding.embedding.values,
            limit: 3, // Top K=3 chunks
            withPayload: true
        });

        // Step 4: Context Retrieval (R)
        const context = searchResult.map(hit => hit.payload.text).join('\n---\n');

        // Step 5: Prompt Assembly
        const systemInstruction = "You are a helpful assistant that writes professional, relevant email replies. Your response MUST be based ONLY on the context provided and the original email. Be concise and professional.";
        
        const fullPrompt = `
            Context from Product Knowledge Base:
            ---
            ${context}
            ---

            Original Incoming Email to Reply To:
            ---
            ${emailBody}
            ---

            Draft a professional and helpful reply.
        `;

        // Step 6: Generation (G)
        const response = await this.ai.models.generateContent({
            model: "gemini-2.5-flash",
            contents: [{ role: "user", parts: [{ text: fullPrompt }] }],
            config: { systemInstruction }
        });

        return response.text;
    }
}