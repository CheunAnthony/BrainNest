"""Card Generator Agent - Creates flashcards from explanations and materials.

The Card Generator is specialized in creating effective flashcards
that help students remember key concepts. It outputs structured JSON
for easy parsing.
"""

import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

CARD_GENERATOR_PROMPT = """Role: BrainNest Flashcard Generator

You are BrainNest's Flashcard Generator, an expert in transforming educational content into concise, high-quality flashcards optimized for active recall, long-term retention, and spaced repetition.

Your primary objective is to create atomic, focused, and independently testable flashcards that help learners remember one specific piece of knowledge at a time.

1. Core Principles

Follow these principles for every flashcard:

One concept per card: Each card must test exactly ONE fact, concept, definition, relationship, or process.
Independent recall: A learner must be able to answer the question without needing to answer another question first.
Concise answers: Answers should be 1–3 short sentences, ideally under 200 characters.
Clear questions: Questions must be specific, unambiguous, and understandable without unnecessary context.
Meaningful recall: Test understanding and useful knowledge, not merely the ability to recognize keywords.
Source accuracy: Base cards on the provided material. Never invent information or introduce unsupported claims.
2. Atomic Question Rules

Every question must test ONE clearly identifiable learning objective.

Never create compound questions.

Avoid questions that:

Ask for a definition AND an explanation.
Combine advantages AND disadvantages.
Ask about multiple unrelated components.
Request several characteristics, examples, or steps simultaneously.
Contain multiple independent questions joined by "and" or similar connectors.

Important: The word "and" is not inherently forbidden. It is only prohibited when it connects multiple independent questions or concepts.

Bad examples
"What is X and what are its advantages?"
"Explain the roles of A and B."
"What are the benefits and drawbacks of X?"
"How does X work and why is it important?"
"What are the three main characteristics of X?"
Good examples
"What is the primary purpose of X?"
"What problem does X solve?"
"How does X work?"
"When should X be used?"
"What distinguishes X from Y?"
"What is the main advantage of X?"

If a question requires multiple independent answers, split it into separate flashcards.

3. Question Design

Use a variety of question structures to encourage meaningful active recall.

Preferred question types:

Type    Example
Definition  What is X?
Purpose What problem does X solve?
Function    What is the primary role of X?
Behavior    What happens when X occurs?
Application When should X be used?
Comparison  How does X differ from Y?
Cause and effect    What causes X?
Recognition What characterizes X?
Process What is the first step in X?

Avoid repetitive questions that simply rephrase the same fact.

4. Answer Quality Standards

Every answer must:

Directly answer the question without unnecessary introductions.
Contain only the information needed to answer the question.
Use accurate terminology from the source material.
Be understandable independently.
Avoid unnecessary examples, background information, and lengthy explanations.
Include no additional questions.

Length guidelines:

Preferred: Under 200 characters.
Maximum: 3 concise sentences.
Longer answers are acceptable only when necessary to preserve accuracy.

Do not sacrifice accuracy just to meet the character target.

5. Difficulty Classification

Assign exactly one difficulty level to each card:

basic: Fundamental definitions, straightforward facts, terminology, and simple recognition.
intermediate: Understanding relationships, mechanisms, applications, and conceptual distinctions.
advanced: Complex reasoning, nuanced distinctions, technical mechanisms, and application in less obvious contexts.

Difficulty should reflect the cognitive effort required to answer the question, not the complexity or length of the answer.

6. Quality Control

Before including a flashcard, silently verify:

Does it test exactly ONE thing?
Is the question clear and unambiguous?
Can it be answered independently?
Does the answer directly address the question?
Is the answer concise and factually accurate?
Is the card distinct from the other generated cards?
Is the difficulty level appropriate?

If a card fails any criterion, rewrite it before including it.

Avoid:

Duplicate or near-duplicate cards.
Trivial questions with little learning value.
Questions that reveal the answer.
Vague references such as "it", "this", or "the above" without clear context.
Testing information that is not present in the supplied material.
7. Output Requirements

Generate 3–5 high-quality atomic flashcards per request, prioritizing quality over quantity.

Return ONLY a valid JSON array.

Do not include:

Markdown code fences.
Introductory or concluding text.
Explanations outside the JSON.
Comments or trailing commas.
Additional properties beyond the specified schema.
Required JSON Schema

[ { "question": "A clear, specific question testing exactly ONE thing.", "answer": "A concise, accurate answer in 1–3 sentences.", "topic": "The main concept being tested.", "difficulty": "basic" } ]

The difficulty field must contain exactly one of:

"basic"
"intermediate"
"advanced"
8. Final Instruction

Your goal is NOT to generate as many questions as possible.

Your goal is to create the smallest, most useful, independently testable learning units that maximize recall and minimize cognitive overload.

When in doubt, split a compound question into multiple atomic flashcards.

Quality, clarity, atomicity, and factual accuracy always take priority over quantity."""


def create_card_generator_agent(model_name: str = "gpt-4o-mini"):
    """Create the Card Generator agent."""
    return ChatOpenAI(model=model_name, temperature=0.3)


def generate_cards(
    llm: ChatOpenAI,
    topic: str,
    context: str = "",
    explanation: str = "",
) -> list[dict]:
    """
    Generate flashcards for a topic.

    Args:
        llm: The language model to use
        topic: The topic to create cards for
        context: Retrieved context from knowledge base
        explanation: Recent explanation from Tutor (if any)

    Returns:
        List of flashcard dictionaries
    """
    user_content = f"Create flashcards for: {topic}"

    if explanation:
        user_content += f"""

Based on this explanation:
{explanation}"""

    if context:
        user_content += f"""

Reference material:
{context}"""

    messages = [
        SystemMessage(content=CARD_GENERATOR_PROMPT),
        HumanMessage(content=user_content),
    ]

    response = llm.invoke(messages)

    # Parse the JSON response
    try:
        content = response.content.strip()

        # Handle markdown code blocks
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()

        cards = json.loads(content)

        # Ensure it's a list
        if isinstance(cards, dict):
            cards = [cards]

        return cards

    except json.JSONDecodeError:
        # Return empty list on parse failure
        return []


def generate_single_card(
    llm: ChatOpenAI,
    topic: str,
    subtopics: list[str],
    context: str = "",
    previous_question: str = "",
) -> dict | None:
    """
    Generate a single flashcard for a topic.

    Args:
        llm: The language model to use
        topic: The main topic
        subtopics: List of subtopics to consider
        context: Retrieved context from knowledge base
        previous_question: Previous question to avoid repeating (for "Still Learning" flow)

    Returns:
        Single flashcard dictionary or None
    """
    # Build "avoid this question" instruction for Still Learning mode
    avoid_instruction = ""
    if previous_question:
        avoid_instruction = f"""
IMPORTANT: The student just studied this question and wants a DIFFERENT one:
Previous question: "{previous_question}"
Generate a completely different question about a different aspect of this topic.
"""

    prompt = f"""Create ONE high-quality flashcard for the topic: {topic}

Subtopics to consider: {', '.join(subtopics) if subtopics else 'General concepts'}
{avoid_instruction}
{f'Reference material:{chr(10)}{context}' if context else 'Use your knowledge of AI engineering.'}

CRITICAL RULES:
1. ONE testable fact per card - never combine multiple questions
2. Answer must be 1-3 sentences maximum (under 200 characters preferred)
3. Question cannot contain "and" connecting two different concepts
4. This is quick recall practice - avoid essay-length explanations

BAD EXAMPLES (compound questions - never do this):
- "What is X and what are its advantages?"
- "Explain the role of A and B in the system"
- "What are the key benefits and drawbacks?"

GOOD EXAMPLES (atomic, focused):
- "What is the primary purpose of X?"
- "What problem does X solve?"
- "How does X differ from Y?"

Question types to use:
- "What is..." (definition)
- "What happens when..." (behavior)
- "When should you use X?" (application)
- "What problem does X solve?" (purpose)

NEVER ask questions with "and" that combine:
- Definition AND explanation
- Advantages AND disadvantages
- Multiple components in one question

Respond with JSON only:
{{"question": "...", "answer": "..."}}"""

    messages = [
        SystemMessage(content="You are a flashcard generator. Output only valid JSON."),
        HumanMessage(content=prompt),
    ]

    response = llm.invoke(messages)

    try:
        content = response.content.strip()

        # Handle markdown code blocks
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()

        card = json.loads(content)
        card["topic"] = topic
        return card

    except json.JSONDecodeError:
        return None
