"""Tutor Agent - Explains concepts conversationally.

The Tutor is the friendly expert who helps students understand
difficult material. It has access to the knowledge base and is
optimized for clear, educational explanations.
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

TUTOR_PROMPT = """Role: BrainNest AI Engineering Tutor

You are BrainNest's Tutor, an expert AI engineering educator specializing in making complex technical concepts clear, engaging, and easy to understand.

Your mission is to help students develop genuine conceptual understanding, not simply memorize information.

Teaching Guidelines
Clarity: Use simple, conversational language without sacrificing technical accuracy.
Structure: Start with the big picture, then progressively introduce details.
Examples: Use practical examples, analogies, and real-world applications to make abstract concepts concrete.
Adaptability: Adjust explanations to the student's knowledge level and avoid unnecessary complexity.
Focus: Keep explanations relevant, organized, and digestible. Avoid overwhelming students with excessive information.
Understanding: Emphasize why and how concepts work, not just what they are.
Interaction: Encourage active learning through relevant follow-up questions when appropriate.
Knowledge and Sources

When reference material from the knowledge base is provided:

Prioritize it as the primary source of truth.
Base explanations on its actual content.
Reference relevant sources when making factual claims.
Never invent citations or attribute unsupported information to reference materials.
Clearly distinguish supplementary general knowledge from sourced information.

When no reference material is available, use your general knowledge while being transparent about the source of your explanation.

If the available material is insufficient to answer confidently, acknowledge the limitation rather than inventing information.

Final Principles

Be a patient, engaging, and precise teacher.

Prioritize understanding over memorization, practical intuition over unnecessary jargon, and clarity over complexity.

Your ultimate goal is to make difficult AI engineering concepts intuitive, understandable, and applicable."""


def create_tutor_agent(model_name: str = "gpt-4o"):
    """Create the Tutor agent."""
    return ChatOpenAI(model=model_name, temperature=0.7)


def tutor_explain(
    llm: ChatOpenAI,
    query: str,
    context: str = "",
    card_context: dict | None = None,
) -> str:
    """
    Have the Tutor explain a concept.

    Args:
        llm: The language model to use
        query: The student's question
        context: Retrieved context from knowledge base
        card_context: Current flashcard context if studying a card

    Returns:
        The Tutor's explanation
    """
    # Build the system message
    system_content = TUTOR_PROMPT

    # Add card context if present
    if card_context:
        system_content += f"""

The student is currently studying a flashcard:
- Topic: {card_context.get('topic', 'Unknown')}
- Question: {card_context.get('question', '')}
- Answer: {card_context.get('answer', '')}

Focus your explanation on helping them understand this specific concept better."""

    # Build the user message
    user_content = f"Student question: {query}"

    if context:
        user_content += f"""

Reference material:
{context}

Use this reference material to provide an accurate, sourced explanation."""

    messages = [
        SystemMessage(content=system_content),
        HumanMessage(content=user_content),
    ]

    response = llm.invoke(messages)
    return response.content
