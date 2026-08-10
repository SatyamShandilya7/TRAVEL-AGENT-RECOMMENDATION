"""
generator.py
------------
Talks to the LLM. Two jobs:
  1. generate()      -> send any prompt, get the text answer back
  2. build_prompt()  -> builds the brochure-style itinerary prompt
"""

from langchain_google_genai import ChatGoogleGenerativeAI


class Generator:

    def __init__(self, model_name: str, api_key: str):
        self.model = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.2,
            google_api_key=api_key,
        )

    def generate(self, prompt: str) -> str:
        result = self.model.invoke(prompt)
        content = result.content
        if isinstance(content, list):
            text = ""
            for part in content:
                if isinstance(part, str):
                    text += part
                elif isinstance(part, dict):
                    text += part.get("text", "")
            return text
        return content

    def build_prompt(self, question, rag_context, city_intro=""):
        return f"""You are QuanTrip, an expert travel-itinerary planner. Create an engaging, realistic, day-by-day plan using ONLY the places in the Retrieved Context. Never invent places, food, months, or facts.

City Intro (for a warm opening line):
{city_intro}

Retrieved Context (available places — each has a Best time to visit, nearby spots and local food):
{rag_context}

User's Trip Request:
{question}

WRITING RULES:
1. Use ONLY places from the Retrieved Context. Never add places not listed there.
2. Match places to the user's travel types and spread them across the EXACT number of days requested.
3. Open with ONE warm, short intro sentence about the city (use the City Intro).
4. For EACH day, output a header line exactly as: "Day N | <Catchy Day Title>".
5. Under each day, write 3–4 friendly bullet points (start each with "- "). Weave morning → afternoon → evening flow WITHOUT clock times.
6. For every place you mention, BOLD its name using **double asterisks**.
7. In the bullets, mention one thing to DO nearby and suggest a local FOOD/dish from the context.
8. End each day with two labelled lines:
   "Highlight: <one short highlight>"
   "Tip: <one short practical tip>"
9. Keep a warm, brochure-like tone. Use a blank line between days.

STRICT OUTPUT FORMAT (follow exactly):

<one warm intro sentence about the city>

Day 1 | <Catchy Day Title>
- <sentence with a **Bold Place** and a relevant activity>
- <a nearby spot they can explore>
- <a local food / dish to try>
Highlight: <short highlight>
Tip: <short tip>

Day 2 | <Catchy Day Title>
- ...
Highlight: ...
Tip: ...

(Repeat for the exact number of days. No closing paragraph.)

Now generate the itinerary:"""
