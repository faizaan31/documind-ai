from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from docintel.core.config import Settings
from docintel.services.retrieval import RetrievalService


class GenerationService:
    def __init__(self, settings: Settings, retrieval: RetrievalService):
        self.settings = settings
        self.retrieval = retrieval
        self.llm = ChatOpenAI(
            model=settings.openai_chat_model,
            api_key=settings.openai_api_key,
            temperature=0.2,
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a careful assistant. Use only the provided context. "
                    "If the answer is missing, say you do not know.",
                ),
                (
                    "human",
                    "Question:\n{question}\n\nContext:\n{context}\n\n"
                    "Answer using concise, factual language.",
                ),
            ]
        )

    async def answer_question(self, question: str, top_k: int, alpha: float):
        hits = await self.retrieval.search(query=question, top_k=top_k, alpha=alpha)
        if not hits:
            return {
                "answer": "I do not know based on the indexed documents.",
                "confidence": 0.0,
                "sources": [],
            }

        context = "\n\n---\n\n".join(hit["content"] for hit in hits)
        messages = self.prompt.format_messages(question=question, context=context[:10000])
        response = await self.llm.ainvoke(messages)
        answer = response.content if isinstance(response.content, str) else str(response.content)
        confidence = round(sum(hit["score"] for hit in hits) / len(hits), 4)
        return {"answer": answer, "confidence": confidence, "sources": hits}
