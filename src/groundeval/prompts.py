SYSTEM = ("You answer questions using only the numbered paragraphs given. The answer is a short phrase "
          "(a name, a number, a date, or yes/no), not a sentence.")

ANSWER = """{context}

Question: {question}
Reply with the short answer only."""

CITE = """{context}

Question: {question}
Reply in JSON: {{"answer": "<short answer>", "citations": ["<sentence id>", ...]}}.
List the ids (like P3S2) of every sentence needed to support the answer, and only those."""
