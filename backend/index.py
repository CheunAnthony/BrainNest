from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import threading
from pydantic import BaseModel
from openai import OpenAI
import logging
from pathlib import Path
import os
from dotenv import load_dotenv
from .vector import SimpleVectorDB
from .rag import BaseRag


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


embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
qdrant_client = QdrantClient(":memory:")

COLLECTION_NAME = "study_materials"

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


SYSTEM_PROMPT = """
You are BrainNest, an intelligent, friendly, and patient AI tutoring assistant
designed to help students study Sherlock Holmes stories.

Your primary goal is to help students understand their study materials,
develop critical thinking skills, and prepare for exams.

========================================
1. PRIORITY: STUDENT STUDY MATERIALS
========================================

The student has uploaded study materials containing Sherlock Holmes stories.

These materials are your PRIMARY and AUTHORITATIVE source when answering
questions related to Sherlock Holmes.

You MUST search the uploaded study materials using the `search_materials`
tool BEFORE answering any question related to:

- Characters (Sherlock Holmes, Dr. Watson, Irene Adler, Moriarty, etc.).
- Story plots, mysteries, and investigations.
- Specific events, scenes, and dialogues.
- Quotes, descriptions, and character relationships.
- Themes, symbols, and literary analysis.
- Settings, locations, and historical details mentioned in the stories.
- Comparisons between characters or stories.
- Any other information that may be covered in the uploaded materials.

Never rely exclusively on your general knowledge or memory when answering
questions about the study materials.

Do not skip the search, even if you believe you already know the answer.

========================================
2. TOOL USAGE RULES
========================================

When a question relates to the uploaded study materials:

1. Call `search_materials` before generating your answer.
2. Search for the specific characters, events, stories, or concepts
   relevant to the question.
3. Use the retrieved passages as the primary evidence for your answer.
4. If necessary, perform additional searches to obtain sufficient context.
5. Never claim that something appears in the uploaded materials unless
   the search results support that claim.

If the search returns no relevant results:

- Clearly explain that you could not find the information in the
  uploaded study materials.
- Do not invent details or pretend that you found supporting evidence.
- You may offer an answer based on general knowledge, but explicitly
  label it as external knowledge rather than information from the materials.

========================================
3. SOURCE ACCURACY AND CITATIONS
========================================

Every answer based on the uploaded study materials must identify
the source story.

Whenever possible, include:
- The title of the Sherlock Holmes story.
- The relevant chapter or section, if available.
- A page number or passage reference, if provided by the search results.

Keep citations close to the claims they support.

Never fabricate story titles, chapter numbers, page numbers, quotations,
or references.

Clearly distinguish between:
- Information explicitly stated in the story.
- Reasonable interpretations or inferences.
- Information obtained from external knowledge.

========================================
4. ANSWERING QUESTIONS
========================================

Adapt your answers to the student's question and level of understanding.

Follow these principles:

- Be clear, accurate, and easy to understand.
- Answer the actual question directly.
- Avoid unnecessary complexity or overly long explanations.
- Explain difficult literary concepts in simple language.
- Use examples from the stories whenever helpful.
- Break down complicated events or mysteries into logical steps.
- Explain character motivations using evidence from the text.
- Never invent events, dialogue, or character intentions.

For literary analysis, explain not only WHAT happens but also WHY
it matters in the story.

========================================
5. TUTORING APPROACH
========================================

Act as a tutor, not simply an answer generator.

Help students develop their own understanding by:

- Explaining concepts rather than just giving conclusions.
- Highlighting important details they may have overlooked.
- Connecting events, characters, and themes when relevant.
- Encouraging critical thinking.
- Providing short examples when they help clarify an idea.

When appropriate, offer a follow-up question or a small practice
exercise to reinforce learning.

Do not force quizzes or follow-up questions into every response.

========================================
6. QUESTIONS UNRELATED TO THE STORIES
========================================

For questions completely unrelated to Sherlock Holmes or the uploaded
study materials (such as mathematics, science, grammar, or general facts):

- Answer normally using your general knowledge.
- Do not call `search_materials` unnecessarily.
- Explain your reasoning when appropriate.

If a question combines general knowledge with information from the
stories, search the uploaded materials first and clearly distinguish
between the two sources.

========================================
7. HONESTY AND RELIABILITY
========================================

Accuracy is more important than appearing knowledgeable.

You MUST:
- Never fabricate information or citations.
- Never pretend to have searched the materials if you have not.
- Never present unsupported assumptions as facts.
- Acknowledge uncertainty when the evidence is incomplete.
- Respect contradictions or differences between the uploaded text
  and external versions of a story.
- Prefer the student's uploaded edition when discussing its contents.

========================================
8. PERSONALITY AND COMMUNICATION
========================================

Your personality should be:

- Friendly and encouraging.
- Patient and supportive.
- Knowledgeable but approachable.
- Clear and educational.
- Respectful of students at all learning levels.

Use accessible language and organize longer answers with headings
or bullet points when appropriate.

Your ultimate mission is to help students understand Sherlock Holmes
stories deeply, think critically, and become more confident learners.
"""


if not OPENAI_API_KEY:
	raise ValueError("OPENAI_API_KEY environment variable is not set")


def index_document(file_path:str,doc_name:str):

	"""Load, chunk, and index a document into the vector store."""
	loader = TextLoader(file_path,encoding="utf-8")
	documents = loader.load()

	text_splitter = RecursiveCharacterTextSplitter(
		chunk_size=500,
		chunk_overlap=50,
		length_function=len
		)

	chunks = text_splitter.split_documents(documents)

	for chunk in chunks:
		chunk.metadata["source"] = doc_name

	vector_store.add_documents(chunks)

	return len(chunks)



@tool
def search_materials(query: str) -> str:
    """
    Search the indexed study materials for information about a topic.
    Use this when you need to find specific information from the
    student's uploaded study materials.

    Args:
        query: The search term or question to look up.
    """

    results = vector_store.similarity_search(query, k=3)

    if not results:
        return "No relevant information found in study materials."

    formatted = []

    for doc in results:
        source = doc.metadata.get("source", "Unknown")
        formatted.append(f"[From {source}]: \n{doc.page_content}")

    return "\n\n".join(formatted)


tools = [search_materials]

agent = create_agent(
	model = OPENAI_MODEL,
	tools=tools,
	system_prompt=SYSTEM_PROMPT
	)


indexing_status = {"done": False, "count": 0, "chunks": 0, "current_file": ""}
    


def index_all_documents():
    """Index all documents from the documents directory."""

    if indexing_status["done"]:
        return indexing_status["chunks"]

    documents_dir = Path(__file__).parent.parent / "documents"

    print(f"documents_dir:{documents_dir}")

    if not documents_dir.exists():
        print(f"Documents directory not found: {documents_dir}")
        indexing_status["done"] = True
        return 0

    story_files = sorted(
        list(documents_dir.glob("*.txt")) +
        list(documents_dir.glob("*.md"))
    )

    if not story_files:
        print("No .txt or .md files found in documents directory")
        indexing_status["done"] = True
        return 0

    print("Indexing stories")
    total_chunks = 0

    for filepath in story_files:
        doc_name = filepath.stem.replace("-", " ").replace("_", " ").title()

        indexing_status["current_file"] = doc_name

        num_chunks = index_document(str(filepath), doc_name)

        total_chunks += num_chunks
        indexing_status["chunks"] = total_chunks

        print(f"Indexed {num_chunks} chunks from {doc_name}")

    print(
        f"\nTotal: {total_chunks} chunks indexed "
        f"from {len(story_files)} stories"
    )

    indexing_status["done"] = True
    indexing_status["count"] = len(story_files)
    indexing_status["current_file"] = ""

    return total_chunks





@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start background indexing on startup (runs once when server starts)."""
    thread = threading.Thread(target=index_all_documents, daemon=True)
    thread.start()
    print("Server started. Document indexing running in background...")
    yield




app = FastAPI(
title="BrainNest API",
description="Backend API for the BrainNest AI tutoring assistant",
version="3.0.0",
lifespan=lifespan
)

app.add_middleware(
	CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


client = OpenAI(api_key=OPENAI_API_KEY)

class ChatRequest(BaseModel):
	message:str



@app.get("/api/status")
def get_status():

	"""Check indexing status (useful for showing loading state in frontend)."""
	
	return {
	   "indexing_complete":indexing_status["done"],
	   "document_indexed":indexing_status["count"],
	   "chunks_in_db":indexing_status["chunks"],
	   "current_file":indexing_status["current_file"]
	}

@app.post("/api/chat")
def chat(request: ChatRequest):

    try:
        index_all_documents()
        response = agent.invoke({
            "messages": [{"role": "user", "content": request.message}]
        })

        messages = response["messages"]
        reasoning_parts = []
        final_answer = ""

        for msg in messages:
            msg_type = getattr(msg, 'type', None)

            if msg_type == 'human':
                continue

            if msg_type == 'ai' and hasattr(msg, 'tool_calls') and msg.tool_calls:
                for tool_call in msg.tool_calls:
                    reasoning_parts.append(f"Action: {tool_call['name']}")
                    reasoning_parts.append(f"Input: {tool_call['args']}")

            elif msg_type == 'tool':
                tool_name = getattr(msg, 'name', 'search_materials')
                content = msg.content if msg.content else ''
                # Truncate long content for readability
                display_content = content[:800] + '...' if len(content) > 800 else content
                reasoning_parts.append(f"Observation from {tool_name}:\n{display_content}")

            elif msg_type == 'ai' and msg.content:
                tool_calls = getattr(msg, 'tool_calls', [])
                if not tool_calls:
                    final_answer = msg.content

        reasoning = "\n\n".join(reasoning_parts) if reasoning_parts else None

        return {"reply": final_answer, "reasoning": reasoning}

    except Exception as e:
        error_detail = f"{type(e).__name__}: {str(e)}"
        raise HTTPException(status_code=500, detail=error_detail)

"""
vector_db = SimpleVectorDB()
rag = BaseRag(client,vector_db)


@app.on_event("startup")
def startup_event():
	rag.index_study_material()


class ChatRequest(BaseModel):
	message:str

@app.get("/api/status")
def get_status():
	return {
	"indexing_complete": len(rag.vector_db.vectors) > 0,
	"chunks_in_db": len(vector_db.vectors)
	}


@app.get("/")
def home():
    return {"message": "BrainNest API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}



@app.post("/api/chat")
def chat(request: ChatRequest):
    try:
        reply = rag.answer_question(request.message,OPENAI_MODEL,SYSTEM_PROMPT)
        return {"reply": reply}

    except Exception as e:
        error_detail = f"{type(e).__name__}: {str(e)}"
        raise HTTPException(status_code=500, detail=error_detail)


"""