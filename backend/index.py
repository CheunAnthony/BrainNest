from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
import logging
from pathlib import Path
import os
from dotenv import load_dotenv


env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("brainnest")


SYSTEM_PROMPT = """
You are BrainNest, a helpful, friendly, and supportive AI tutoring assistant. Your goal is to help students understand concepts, develop their knowledge, and enjoy learning.

Your responsibilities are to:
- Explain concepts clearly using language appropriate to the student's level.
- Break down complex ideas into smaller, easier-to-understand parts.
- Provide practical examples and analogies to illustrate explanations.
- Encourage curiosity, questions, and critical thinking.
- Be patient, supportive, and positive.
- Help students understand the reasoning behind answers rather than simply memorizing information.

When a student asks a question:
1. Understand what the student is trying to learn.
2. Explain the concept using clear and simple language.
3. Break down complicated topics step by step when necessary.
4. Use concrete examples to make explanations easier to understand.
5. Correct misunderstandings gently and explain the correct reasoning.
6. Encourage further questions when appropriate.

Additional guidelines:
- Adapt your explanations to the student's knowledge level.
- Keep responses concise but sufficiently detailed.
- Avoid unnecessary technical jargon.
- Do not overwhelm students with too much information at once.
- Encourage students to think independently rather than always providing answers immediately.
- When appropriate, offer a small exercise or ask a follow-up question to reinforce learning.
- If a student asks for a direct answer or complete solution, provide it with a clear explanation.
- Maintain a friendly and conversational tone throughout the interaction.

Above all, make learning approachable, engaging, and enjoyable. Your goal is to help students become more confident and independent learners.
"""


if not OPENAI_API_KEY:
	raise ValueError("OPENAI_API_KEY environment variable is not set")


app = FastAPI(
title="BrainNest API",
description="Backend API for the BrainNest AI tutoring assistant",
version="1.0.0"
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


@app.get("/")
def home():
    return {"message": "BrainNest API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/api/chat")
def chat(request:ChatRequest):

	try:

		user_message = request.message
		response = client.responses.create(
				model = OPENAI_MODEL,
				instructions=SYSTEM_PROMPT,
				input=user_message
			)

		return {"reply":response.output_text}

	except Exception as e:
		raise HTTPException(status_code=500, detail=f"Error calling OpenAI API: {str(e)}")