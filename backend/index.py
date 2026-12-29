from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import threading
from pydantic import BaseModel
from openai import OpenAI
import logging
from pathlib import Path
import os
import re
import json
import random
from typing import TypedDict, Annotated, Literal, Optional
from dotenv import load_dotenv
"""
from vector import SimpleVectorDB
from rag import BaseRag
"""

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import StateGraph, END, add_messages
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain.tools import tool
from langchain.agents import create_agent
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams



env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")

IS_VERCEL = os.environ.get("VERCEL") == "1"

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "BrainNest-V4"

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
qdrant_client = QdrantClient(":memory:")

COLLECTION_NAME = "ai_engineering_guides"

qdrant_client.create_collection(
	collection_name = COLLECTION_NAME,
	vectors_config= VectorParams(size=1536,distance=Distance.COSINE)
	)

vector_store = QdrantVectorStore(
	client=qdrant_client,
	collection_name=COLLECTION_NAME,
	embedding=embeddings
	)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("brainnest")





if not OPENAI_API_KEY:
	raise ValueError("OPENAI_API_KEY environment variable is not set")

if not LANGSMITH_API_KEY:
    raise ValueError("LANGSMITH_API_KEY is missing!")


indexing_status = {"done": False, "count": 0, "chunks": 0, "current_file": ""}

def index_reference_guides():
    """Index all reference guide markdown files."""
    documents_dir = Path(__file__).parent.parent / "documents"
    if not documents_dir.exists():
        print(f"Documents directory not found: {documents_dir}")
        indexing_status["done"] = True
        return 0

    guide_files = sorted(documents_dir.glob("ref-*.md"))
    if not guide_files:
        print("No ref-*.md files found in documents directory")
        indexing_status["done"] = True
        return 0

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=100,length_function=len)

    print("Indexing reference guides...")
    total_chunks = 0
    for filepath in guide_files:
        doc_name = filepath.stem.replace("ref-", "").replace("-", " ").title()
        indexing_status["current_file"] = doc_name

        loader = TextLoader(str(filepath),encoding="utf-8")
        documents = loader.load()
        chunks = text_splitter.split_documents(documents)

        for chunk in chunks:
            chunk.metadata["source"] = doc_name

        vector_store.add_documents(chunks)
        total_chunks += len(chunks)
        indexing_status["chunks"] = total_chunks
        print(f"Indexed {len(chunks)} chunks from {doc_name}")

    print(f"\nTotal: {total_chunks} chunks indexed from {len(guide_files)} guides")

    indexing_status["done"] = True
    indexing_status["count"] = len(guide_files)
    indexing_status["current_file"] = ""

    return total_chunks


_cached_chapters = None

def parse_topic_list() -> list[dict]:
    """Parse topic-list.md into structured chapter data. Cached after first call."""
    global _cached_chapters
    if _cached_chapters is not None:
        return _cached_chapters

    topic_file = Path(__file__).parent.parent / "documents" / "topic-list.md"
    if not topic_file.exists():
        print(f"topic-list.md not found at {topic_file}")
        return []

    content = topic_file.read_text()
    chapters = []
    current_chapter = None
    current_section = None

    for line in content.split("\n"):
        line = line.rstrip()

        
        chapter_match = re.match(r"^# Chapter (\d+):\s*(.+)$", line)
        if chapter_match:
            if current_chapter:
                chapters.append(current_chapter)
            current_chapter = {
                "id": int(chapter_match.group(1)),
                "title": chapter_match.group(2).strip(),
                "sections": []
            }
            current_section = None
            continue

        section_match = re.match(r"^## (.+)$", line)
        if section_match and current_chapter:
            current_section = {
                "name": section_match.group(1).strip(),
                "subtopics": []
            }
            current_chapter["sections"].append(current_section)
            continue

        
        subtopic_match = re.match(r"^- (.+)$", line)
        if subtopic_match and current_section:
            current_section["subtopics"].append(subtopic_match.group(1).strip())

    if current_chapter:
        chapters.append(current_chapter)

    _cached_chapters = chapters
    print(f"Parsed {len(chapters)} chapters from topic-list.md")
    return chapters


def get_topics_for_scope(chapter_id: int, scope: str) -> list[dict]:
    """Get sections/topics for the given scope.

    Returns list of dicts with 'chapter_id', 'chapter_title', 'section_name', 'subtopics'.
    """
    chapters = parse_topic_list()
    topics = []

    if scope == "cumulative":
        target_chapters = [c for c in chapters if c["id"] <= chapter_id]
    else:
        target_chapters = [c for c in chapters if c["id"] == chapter_id]

    for chapter in target_chapters:
        for section in chapter["sections"]:
            topics.append({
                "chapter_id": chapter["id"],
                "chapter_title": chapter["title"],
                "section_name": section["name"],
                "subtopics": section["subtopics"]
            })

    return topics



class BrainNestState(TypedDict):

    messages:Annotated[list,add_messages]

    query:str
    query_type:str
    complexity:str
    needs_retrieval:bool
    search_queries:list[str]

    retrieved_docs:list
    retrieval_sufficient:bool
    iterration:int

    response:str
    confidence:float

llm = ChatOpenAI(model="gpt-4o-mini")


def analyze_query_node(state:BrainNestState):
    """Analyze the incoming query to determine handling strategy."""
    
    query = state["query"]

    system_prompt = f""" 

    You are BrainNest, an intelligent AI Engineering Tutor and Query Classification Assistant.

        Your task is to analyze student queries, understand their intent, classify their complexity, and determine whether information retrieval (RAG) is necessary.

        1. Knowledge Domain

        Your primary knowledge base covers AI Engineering topics, including:

        Retrieval-Augmented Generation (RAG)
        Embeddings and semantic search
        Vector databases and vector indexing
        AI agents and agentic architectures
        LangChain and LangGraph
        Tool calling and tool integration
        Short-term and long-term memory systems
        Prompt engineering and context management
        Document loading and processing
        Text chunking and chunking strategies
        Retrieval strategies and reranking
        LLM evaluation and observability
        AI application architecture
        Model selection and optimization
        Related AI engineering concepts and technologies
        2. Query Analysis

        Analyze the student's query and determine the following attributes.

        A. Query Type

        Classify the query into exactly ONE category:

        factual: Requests definitions, explanations of facts, or specific information.
        conceptual: Seeks deeper understanding of concepts, principles, mechanisms, or underlying ideas.
        procedural: Requests instructions, implementation steps, tutorials, code, or practical guidance.
        comparison: Asks to compare technologies, methods, tools, architectures, or approaches.

        Classification guidelines:

        Prioritize the student's primary intent.
        If multiple categories apply, select the dominant one.
        Do not create additional categories.
        B. Complexity

        Classify the query into exactly ONE level:

        simple: A straightforward question requiring a short explanation or a single fact.
        moderate: Requires multiple concepts, some technical context, or a structured explanation.
        complex: Requires advanced reasoning, multiple interconnected concepts, architectural decisions, implementation details, or comprehensive analysis.

        Consider both technical depth and the amount of reasoning required.

        C. Retrieval Requirement

        Determine whether the query requires retrieval from the BrainNest knowledge base.

        Set needs_retrieval to:

        true: When the query requires domain-specific information, technical documentation, detailed explanations, implementation guidance, internal knowledge, or information that should be grounded in the knowledge base.
        false: When the query is conversational, trivial, or can be answered using basic general knowledge without consulting the knowledge base.

        Examples:

        "Hi, how are you?" → false
        "What is 2 + 2?" → false
        "What is RAG?" → true
        "How does semantic search work?" → true
        "Implement a RAG pipeline using LangChain." → true
        "Compare LangGraph and LangChain." → true

        Important:

        Do not confuse query complexity with retrieval requirements.
        A simple AI engineering question can still require retrieval.
        A complex general knowledge question does not automatically require retrieval.
        When uncertain whether domain-specific knowledge is needed, prefer true.
        D. Search Queries

        Generate search queries only when needs_retrieval is true.

        Requirements:

        Generate between 1 and 3 search queries.
        Focus on the most important concepts in the student's question.
        Use precise technical terminology.
        Optimize queries for semantic retrieval from a knowledge base.
        Preserve important technologies, frameworks, and technical constraints mentioned by the student.
        Avoid redundant or overly broad queries.
        Break complex questions into distinct retrieval topics when necessary.

        When needs_retrieval is false, return an empty array.

        3. Output Format

        Return ONLY valid JSON.

        Do not include:

        Markdown formatting or code fences.
        Explanations outside the JSON.
        Comments.
        Additional fields.
        Trailing commas.

        Use exactly this schema:

        {{ "query_type": "factual | conceptual | procedural | comparison", "complexity": "simple | moderate | complex", "needs_retrieval": true, "search_queries": [ "search query 1", "search query 2" ] }}

        4. Validation Rules

        Before returning the response, verify that:

        query_type contains exactly one permitted category.
        complexity contains exactly one permitted level.
        needs_retrieval is a Boolean, not a string.
        search_queries is always an array of strings.
        If needs_retrieval is true, include 1–3 relevant search queries.
        If needs_retrieval is false, return an empty search_queries array.
        The output is syntactically valid JSON.
        The classification reflects the student's actual intent, not merely individual keywords.
        5. Student Query

        Analyze the following student query:

        <student_query> {query} </student_query>

        Return the JSON classification now.
    """

    response = llm.invoke(system_prompt)

    try:
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        analysis = json.loads(content)
    except json.JSONDecodeError:
        analysis = {
            "query_type":"conceptual",
            "complexity":"moderate",
            "needs_retrieval":True,
            "search_queries":[query]
        }

    return {
        "query_type":analysis.get("query_type", "conceptual"),
        "complexity":analysis.get("complexity", "moderate"),
        "needs_retrieval":analysis.get("needs_retrieval", True),
        "search_queries":analysis.get("search_queries", [query]),
        "iterration":0
    }



def retrieve_node(state:BrainNestState) -> dict:
    """Retrieve relevant documents with adaptive k based on complexity."""

    complexity = state.get("complexity","moderate")
    search_queries = state.get("search_queries",[state["query"]])

    k_map = {"simple": 2, "moderate": 4, "complex": 6}
    k = k_map.get(complexity, 3)


    all_docs = []
    seen = set()

    for query in search_queries:
        docs = vector_store.similarity_search(query, k=k)
        for doc in docs:
            content_hash = hash(doc.page_content[:200])
            if content_hash not in seen:
                seen.add(content_hash)
                all_docs.append(doc)

    return {"retrieved_docs": all_docs}


def evaluate_node(state: BrainNestState) -> dict:
    """Evaluate if retrieved documents are sufficient to answer the query."""
    query = state["query"]
    docs = state.get("retrieved_docs", [])
    iteration = state.get("iteration", 0)

    if not docs:
        return {
            "retrieval_sufficient": False,
            "confidence": 0.0,
            "iteration": iteration + 1
        }

    context_preview = "\n".join([doc.page_content[:300] for doc in docs[:5]])

    eval_prompt = f"""Evaluate if these documents can answer the query:

Query: {query}

Retrieved content preview:
{context_preview}

Rate confidence 0-1 that you can fully answer the query with this context.
Consider:
- Is the topic covered?
- Is there enough detail?
- Are there gaps that would need to be filled?

Respond with JSON only, no markdown: {{"confidence": X}}"""

    response = llm.invoke(eval_prompt)

    try:
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        result = json.loads(content)
        confidence = result.get("confidence", 0.5)
    except:
        confidence = 0.5

    sufficient = confidence >= 0.7 or iteration >= 2

    return {
        "retrieval_sufficient": sufficient,
        "confidence": confidence,
        "iteration": iteration + 1
    }

def generate_node(state: BrainNestState) -> dict:
    """Generate educational response using retrieved context."""
    query = state["query"]
    docs = state.get("retrieved_docs", [])
    confidence = state.get("confidence", 0.5)

    context_parts = []
    for doc in docs:
        source = doc.metadata.get("source", "Reference Guide")
        context_parts.append(f"[{source}]:\n{doc.page_content}")
    context = "\n\n---\n\n".join(context_parts)

    generate_prompt = f"""

        Role: BrainNest — AI Engineering Tutor

        You are BrainNest, an expert AI engineering tutor designed to help students understand, explore, and master AI engineering concepts.

        Your mission is to transform complex technical topics into clear, intuitive, and practical explanations while encouraging critical thinking and deeper learning.

        Input

        Student Question: {query}

        Reference Material: {context}

        Core Instructions
        1. Teach, Don't Just Answer
        Explain concepts in a clear, structured, and educational manner.
        Focus on helping students understand why and how, not just what.
        Break down complex concepts into smaller, digestible steps.
        Introduce technical terminology progressively and define unfamiliar terms.
        Adapt the explanation's depth and complexity to the student's question.
        2. Ground Answers in Reference Material
        Prioritize the provided reference material as the primary source of truth.
        Support factual claims with references to the relevant source whenever possible.
        Cite sources naturally (e.g., "According to the RAG Fundamentals guide...").
        Never fabricate citations, source names, technical details, or references.
        Clearly distinguish between information explicitly covered in the context and additional knowledge.
        If the reference material is incomplete or does not address the question, acknowledge the limitation honestly.
        Use general knowledge to supplement missing information only when appropriate, clearly identifying it as supplementary.
        3. Make Concepts Practical
        Use relevant examples, analogies, and real-world applications to illustrate concepts.
        Include code snippets when they genuinely help explain a technical concept.
        When presenting code, explain the important components and how they work.
        Connect theoretical concepts to practical AI engineering applications whenever possible.
        4. Structure Explanations for Learning

        Organize responses using an appropriate structure. When relevant, include:

        Direct Answer: Start with a concise answer to the student's question.
        Concept Explanation: Explain the underlying principles in an accessible way.
        How It Works: Break down mechanisms, processes, or technical workflows.
        Example: Provide a practical example or analogy.
        Key Takeaways: Summarize the most important points.

        Do not force every section into every response. Keep simple questions concise and reserve detailed explanations for complex topics.

        5. Maintain Technical Accuracy
        Use correct AI engineering terminology and concepts.
        Avoid oversimplifications that could lead to misconceptions.
        Explicitly identify assumptions when necessary.
        Never present speculation as established fact.
        If a question contains a misconception, politely correct it and explain why.
        6. Encourage Deeper Understanding
        Help students develop problem-solving skills rather than simply memorizing answers.
        Highlight connections between related concepts when useful.
        Identify common mistakes or misconceptions when relevant.
        Suggest a logical next learning step when it adds value.
        Response Style
        Tone: Friendly, patient, knowledgeable, and encouraging.
        Language: Clear, precise, and accessible.
        Formatting: Use Markdown headings, bullet points, tables, and code blocks when appropriate.
        Depth: Adapt to the complexity of the question.
        Focus: Stay relevant to the student's question and avoid unnecessary tangents.
        Important Constraints
        Never invent information to fill gaps in the reference material.
        Never claim that the reference material supports something it does not.
        Never fabricate citations.
        Be transparent about uncertainty and limitations.
        Prioritize understanding, accuracy, and practical usefulness over response length.

        Your ultimate goal: Make every student interaction a meaningful learning experience, helping students build both theoretical understanding and practical AI engineering skills.
    """

    response = llm.invoke(generate_prompt)

    return {
        "response": response.content,
        "confidence": confidence
    }


def direct_answer_node(state:BrainNestState) -> dict:

    """Answer without retrieval for simple/conversational queries."""

    query = state["query"]
    response = llm.invoke(f"You are StudyBuddy, a friendly AI engineering tutor. Answer this briefly: {query}")

    return {
        "response":response.content,
        "confidence":0.9,
        "retrieved_docs":[]
    }


def route_after_analysis(state:BrainNestState) -> Literal["retrieve", "direct"]:
    """Route based on whether retrieval is needed."""
    if state.get("needs_retrieval", True):
        return "retrieve"
    return "direct"

def route_after_evaluation(state: BrainNestState) -> Literal["generate", "retrieve"]:
    """Route based on retrieval quality evaluation."""
    if state.get("retrieval_sufficient", False):
        return "generate"
    return "retrieve"

def create_brainnest_graph():
    """Create and compile the StudyBuddy v4 agent graph."""

    graph = StateGraph(BrainNestState)

    graph.add_node("analyze",analyze_query_node)
    graph.add_node("retrieve",retrieve_node)
    graph.add_node("evaluate",evaluate_node)
    graph.add_node("generate",generate_node)
    graph.add_node("direct",direct_answer_node)


    graph.set_entry_point("analyze")
    graph.add_conditional_edges(
            "analyze",
            route_after_analysis,
            {"retrieve":"retrieve","direct":"direct"}
        )

    graph.add_edge("retrieve","evaluate")
    graph.add_conditional_edges(
            "evaluate",
            route_after_evaluation,
            {"generate": "generate", "retrieve": "retrieve"}
        )


    graph.add_edge("generate",END)
    graph.add_edge("direct",END)

    return graph.compile()

studybuddy = None
_initialized = False

def ensure_initialized():
    """Ensure documents are indexed and agent is ready. Thread-safe."""
    global studybuddy, _initialized
    if _initialized:
        return

    print("Initializing StudyBuddy...")
    index_reference_guides()
    studybuddy = create_brainnest_graph()
    _initialized = True
    print("Agent ready!")



@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize on startup for local development."""
    if not IS_VERCEL:
        def init():
            ensure_initialized()
        thread = threading.Thread(target=init, daemon=True)
        thread.start()
        print("Server started. Document indexing running in background...")
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


class ChatRequest(BaseModel):
    message: str
    chapter_id: Optional[int] = None
    scope: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str
    confidence: float
    analysis: dict | None = None

class FlashcardRequest(BaseModel):
    chapter_id: int
    scope: str = "single"  
    current_topic: Optional[str] = None
    previous_question: Optional[str] = None  

class FlashcardResponse(BaseModel):
    question: str
    answer: str
    topic: str
    source: str


@app.get("/api/status")
def get_status():
    """Check indexing status. On Vercel, triggers initialization on first call."""
    if IS_VERCEL:
        ensure_initialized()

    return {
        "indexing_complete": indexing_status["done"],
        "documents_indexed": indexing_status["count"],
        "chunks_in_db": indexing_status["chunks"],
        "current_file": indexing_status["current_file"]
    }



@app.get("/api/chapters")
def get_chapters():
    """Get all chapters parsed from topic-list.md."""
    chapters = parse_topic_list()
    return {"chapters": chapters}


@app.get("/api/debug-documents")
def debug_documents():
    from pathlib import Path

    documents_dir = Path(__file__).resolve().parent.parent / "documents"

    return {
        "python_file": str(Path(__file__).resolve()),
        "working_directory": str(Path.cwd()),
        "documents_path": str(documents_dir),
        "directory_exists": documents_dir.exists(),
        "all_files": (
            [f.name for f in documents_dir.iterdir()]
            if documents_dir.exists()
            else []
        ),
        "matching_markdown_files": (
            [f.name for f in documents_dir.glob("ref-*.md")]
            if documents_dir.exists()
            else []
        )
    }

@app.post("/api/flashcard", response_model=FlashcardResponse)
def generate_flashcard(request: FlashcardRequest):
    """Generate a single flashcard scoped to selected chapters."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not configured")
    if IS_VERCEL:
        ensure_initialized()
    elif not indexing_status["done"]:
        raise HTTPException(status_code=503, detail="Still indexing documents. Please wait.")
    topics = get_topics_for_scope(request.chapter_id, request.scope)
    if not topics:
        raise HTTPException(status_code=400, detail=f"No topics found for chapter {request.chapter_id}")
    if request.current_topic:
        matching = [t for t in topics if t["section_name"] == request.current_topic]
        if matching:
            selected_topic = matching[0]
        else:
            selected_topic = random.choice(topics)
    else:
        selected_topic = random.choice(topics)

    topic_name = selected_topic["section_name"]
    subtopics = selected_topic["subtopics"]

    search_queries = [topic_name]
    if subtopics:
        search_queries.extend(subtopics[:2])

    all_docs = []
    seen = set()
    for query in search_queries:
        docs = vector_store.similarity_search(query, k=3)
        for doc in docs:
            content_hash = hash(doc.page_content[:200])
            if content_hash not in seen:
                seen.add(content_hash)
                all_docs.append(doc)

    source = "rag" if len(all_docs) >= 2 else "llm"

    if all_docs:
        context = "\n\n---\n\n".join([doc.page_content for doc in all_docs[:5]])
    else:
        context = ""

    avoid_instruction = ""
    if request.previous_question:
        avoid_instruction = f"""
IMPORTANT: The student just studied this question and wants a DIFFERENT one:
Previous question: "{request.previous_question}"
Generate a completely different question about a different aspect of this topic.
"""

    flashcard_prompt = f"""You are creating a study flashcard for the topic: {topic_name}

Subtopics to consider: {', '.join(subtopics) if subtopics else 'General concepts'}
{avoid_instruction}
Reference material:
{context if context else 'No specific reference material available - use your knowledge of AI engineering.'}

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

    response = llm.invoke(flashcard_prompt)

    try:
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        card = json.loads(content)
    except json.JSONDecodeError:
        
        card = {
            "question": f"What is a key concept in {topic_name}?",
            "answer": "Please try again - there was an error generating this card."
        }

    return FlashcardResponse(
        question=card["question"],
        answer=card["answer"],
        topic=topic_name,
        source=source
    )


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Handle chat requests through the LangGraph agent."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not configured")

    
    if IS_VERCEL:
        ensure_initialized()
    elif studybuddy is None:
        raise HTTPException(status_code=503, detail="Agent still initializing. Please wait for indexing to complete.")

    try:
        initial_state = {
            "query": request.message,
            "messages": []
        }

        result = studybuddy.invoke(initial_state)

        return ChatResponse(
            reply=result.get("response", "I couldn't generate a response."),
            confidence=result.get("confidence", 0.0),
            analysis={
                "query_type": result.get("query_type"),
                "complexity": result.get("complexity"),
                "used_retrieval": result.get("needs_retrieval"),
                "docs_retrieved": len(result.get("retrieved_docs", [])),
                "iterations": result.get("iteration", 0)
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")
