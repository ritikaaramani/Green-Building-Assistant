"""'Ask the assistant': a grounded chatbot over the project's own data and models (M1-M4, recommendations, versions).

router.py   works out what is asked and which building (deterministic, testable)
data.py     reads the real pipeline outputs only (never the stand-in fallbacks of api/app.py or api/site.py)
facts.py    turns those rows into short fact sentences, each with its unit and source
llm.py      Groq chat completions over urllib (key from GROQ_API_KEY only, never logged or returned)
service.py  question -> intent -> facts -> LLM answer (numbers checked against the facts) -> sources and links
"""
