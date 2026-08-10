"""
retriever.py
------------
Formats retrieved place Documents into clean text (with best time, nearby
spots + local food) that the itinerary LLM can read.
"""


class Retriever:

    def __init__(self, retriever):
        self.retriever = retriever

    def search_documents(self, question: str) -> str:
        documents = self.retriever.invoke(question)
        return self.format_context(documents)

    def format_context(self, documents: list) -> str:
        if not documents:
            return ""

        blocks = []
        for i, doc in enumerate(documents, start=1):
            m = doc.metadata
            nearby = (m.get("nearby_places") or "").replace(",", ", ")
            food = (m.get("local_food") or "").replace(",", ", ")
            best_time = m.get("best_time") or ""
            months = (m.get("ideal_months") or "").replace(",", ", ")
            area = m.get("area") or ""

            block = (
                f"[{i}] {m.get('place', 'unknown')} ({m.get('city', '')}"
                f"{', ' + area if area else ''})\n"
                f"About: {doc.page_content}\n"
                f"Best time to visit: {best_time or 'anytime'}"
                f"{'  |  Ideal months: ' + months if months else ''}\n"
                f"Nearby: {nearby}\n"
                f"Local food: {food}"
            )
            blocks.append(block)

        return "\n\n".join(blocks)
