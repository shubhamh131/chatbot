def build_prompt(user_query: str, context: str):
    if not user_query or not context:
        raise ValueError("user query and context cannot be empty")
    if not isinstance(user_query, str) or not isinstance(context, str):
        raise ValueError("user query and context should be in string")
    if not user_query.strip() or not context.strip():
        raise ValueError("Input cannot be empty or whitespace-only.")
    return f"""
    Document Context:
    {context}

    User Question:
    {user_query}

    Provide a direct and relevant answer.
    """
