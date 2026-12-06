MULTI_QUERY_PROMPT = """Rewrite the user question into {n} different search queries.

Example:
Original: Who founded Google?
Google founders
Google company founders
Larry Page Sergey Brin Google

Now rewrite this original into {n} different search queries. Output only the queries, one per line.
Original: {query}
"""

HISTORY_AWARE_PROMPT = """Rewrite the follow-up as one standalone question.
Replace words like "it", "they", "he", "that", and "a number" using the chat history.
Return only the question. Do not include User: or Assistant:.

Chat history:
{history}

Follow-up question: {question}
"""

ANSWER_PROMPT = """Repeat the one evidence line that answers the question.
Keep the names, dates, and numbers from that line.
Do not write a numbered list. Do not repeat the question.

Question: {query}

Evidence:
{documents}

Answer:"""

