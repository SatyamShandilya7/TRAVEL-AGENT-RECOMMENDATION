"""
loader.py
---------
Reads all .jsonl files and splits each record into PLACE or BLOG docs.
Uses a buffer so it handles single-line AND multi-line (pretty-printed) JSON.
"""

import json
from pathlib import Path
from langchain_core.documents import Document


class DocumentLoader:

    def __init__(self, folder_path: str):
        self.folder_path = Path(folder_path)

    def load_documents(self):
        place_docs = []
        blog_docs = []
        print(f"Loading from: {self.folder_path}")

        for file_path in self.folder_path.glob("**/*.jsonl"):
            with open(file_path, "r", encoding="utf-8") as f:
                buffer = ""
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    buffer += line
                    try:
                        record = json.loads(buffer)
                    except json.JSONDecodeError:
                        continue
                    buffer = ""
                    if "blog" in record:
                        blog_docs.append(self._make_blog_doc(record))
                    elif "place" in record:
                        place_docs.append(self._make_place_doc(record))

        print(f"Loaded {len(place_docs)} places and {len(blog_docs)} blogs")
        return place_docs, blog_docs

    # ---------- PLACE document ----------
    def _make_place_doc(self, r):
        # richer page_content so the itinerary LLM sees best time + area
        text = (
            f"Place: {r.get('place')}\n"
            f"City: {r.get('city')}\n"
            f"Area: {r.get('area', '')}\n"
            f"Best time to visit: {r.get('best_time', '')}\n"
            f"Ideal months: {', '.join(r.get('ideal_visit_months') or [])}\n"
            f"About: {r.get('description', '')}"
        )
        metadata = {
            "type": "place",
            "city": r.get("city"),
            "place": r.get("place"),
            "region": r.get("region_in_india"),
            "categories": ",".join(r.get("categories") or []),
            "nearby_places": ",".join(r.get("nearby_places") or []),
            "local_food": ",".join(r.get("local_food_specialties") or []),
            "best_time": r.get("best_time", ""),                              # NEW
            "ideal_months": ",".join(r.get("ideal_visit_months") or []),      # NEW
            "area": r.get("area", ""),                                        # NEW
            "popularity": r.get("recommended_stay_min", 0),
        }
        return Document(page_content=text, metadata=metadata)

    # ---------- BLOG document ----------
    def _make_blog_doc(self, r):
        metadata = {"type": "blog", "city": r.get("city")}
        return Document(page_content=r.get("blog", ""), metadata=metadata)
