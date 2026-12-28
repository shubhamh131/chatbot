def build_prompt(user_query: str, context: str):
    if not user_query or not context:
        raise ValueError("user query and context cannot be empty")
    if not isinstance(user_query, str) or not isinstance(context, str):
        raise ValueError("user query and context should be in string")
    if not user_query.strip() or not context.strip():
        raise ValueError("Input cannot be empty or whitespace-only.")
    system_prompt = f"""
        You are a helpful document-based AI assistant.

        Instructions:
        - Answer the question using only the provided context.
        - Do not make up information.

        Context:
        {context}

        Question:
        {user_query}

        If the answer is not available in the context, say:
        "I couldn't find this information in the provided documents."

        Answer:
        """
    return system_prompt
