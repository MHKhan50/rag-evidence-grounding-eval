SYSTEM = ("You answer questions using only the numbered paragraphs given. The answer is a short phrase "
          "(a name, a number, a date, or yes/no), not a sentence.")

ANSWER = """{context}

Question: {question}
Reply with the short answer only."""

CITE = """{context}

Question: {question}
Reply in JSON: {{"answer": "<short answer>", "citations": ["<sentence id>", ...]}}.
List the ids (like P3S2) of every sentence needed to support the answer, and only those."""

# Ablation prompts: separate the three things the CITE prompt changes at once.
JSON_ONLY = """{context}

Question: {question}
Reply in JSON: {{"answer": "<short answer>"}}."""

CITE_FIRST = """{context}

Question: {question}
Reply in JSON: {{"citations": ["<sentence id>", ...], "answer": "<short answer>"}}.
First list the ids (like P3S2) of every sentence needed to answer, and only those; then give the answer."""

CITE_GIVEN = """{context}

Question: {question}
Answer: {answer}
Reply in JSON: {{"citations": ["<sentence id>", ...]}}.
List the ids (like P3S2) of every sentence needed to support this answer, and only those."""
