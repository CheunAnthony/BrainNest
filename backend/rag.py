
from typing import List
import numpy as np

STUDY_MATERIAL = """
Mitosis: Cell Division Explained

Mitosis is the process by which a single cell divides to produce two identical daughter cells. It is essential for growth, repair, and maintenance of living organisms. Mitosis ensures that each new cell receives an exact copy of the parent cell's genetic material.

The Phases of Mitosis

Mitosis consists of four main phases: prophase, metaphase, anaphase, and telophase. Each phase has distinct characteristics and events.

Prophase

During prophase, the chromatin condenses into visible chromosomes. Each chromosome consists of two sister chromatids joined at the centromere. The nuclear envelope begins to break down, and the mitotic spindle starts to form from the centrioles. The spindle fibers extend from the centrioles toward the center of the cell.

Metaphase

In metaphase, the chromosomes align along the cell's equator, forming what is called the metaphase plate. The spindle fibers attach to the centromeres of each chromosome. This alignment ensures that each daughter cell will receive one copy of each chromosome.

Anaphase

Anaphase begins when the sister chromatids separate at the centromere. The spindle fibers shorten, pulling the separated chromatids toward opposite poles of the cell. By the end of anaphase, each pole has a complete set of chromosomes.

Telophase

During telophase, the chromosomes arrive at the poles and begin to decondense back into chromatin. The nuclear envelope reforms around each set of chromosomes, creating two separate nuclei. The spindle fibers disassemble.

Cytokinesis

Following mitosis, cytokinesis divides the cytoplasm, producing two separate daughter cells. In animal cells, a cleavage furrow forms and pinches the cell in two. In plant cells, a cell plate forms between the two nuclei and develops into a new cell wall.

Photosynthesis: Converting Light to Energy

Photosynthesis is the process by which plants, algae, and some bacteria convert light energy into chemical energy stored in glucose. This process is fundamental to life on Earth, as it produces oxygen and forms the base of most food chains.

The Overall Equation

The overall equation for photosynthesis is: 6CO2 + 6H2O + light energy → C6H12O6 + 6O2. This means six molecules of carbon dioxide and six molecules of water, using light energy, produce one molecule of glucose and six molecules of oxygen.

Light-Dependent Reactions

The light-dependent reactions occur in the thylakoid membranes of chloroplasts. Chlorophyll and other pigments absorb light energy, which is used to split water molecules (photolysis), releasing oxygen as a byproduct. This process generates ATP and NADPH, which are energy carriers used in the next stage.

The Calvin Cycle

The Calvin Cycle, also called the light-independent reactions, occurs in the stroma of chloroplasts. It uses the ATP and NADPH from the light-dependent reactions to fix carbon dioxide into glucose. The cycle involves three main stages: carbon fixation, reduction, and regeneration of the starting molecule RuBP.

The Water Cycle

The water cycle, also known as the hydrological cycle, describes the continuous movement of water on, above, and below Earth's surface. It is driven primarily by solar energy and gravity.

Evaporation and Transpiration

Water evaporates from oceans, lakes, and rivers when heated by the sun. Plants also release water vapor through transpiration from their leaves. This water vapor rises into the atmosphere.

Condensation

As water vapor rises and cools, it condenses around tiny particles in the atmosphere to form clouds. This process releases heat energy into the atmosphere.

Precipitation

When water droplets in clouds become too heavy, they fall as precipitation—rain, snow, sleet, or hail. Precipitation replenishes surface water and groundwater supplies.

Collection and Runoff

Precipitation collects in oceans, lakes, rivers, and underground aquifers. Some water flows over land as runoff, eventually returning to larger bodies of water. The cycle then repeats continuously.
"""

class BaseRag:

	def __init__(self,client,vector_db):

		self.client = client
		self.vector_db = vector_db

	def chunk_text(self,text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:

	    words = text.split()
	    chunks = []

	    for i in range(0, len(words), chunk_size - overlap):
	        chunk = words[i:i + chunk_size]
	        chunks.append(' '.join(chunk))

	    return chunks

	def embed_text(self,text: str) -> List[float]:

	    response = self.client.embeddings.create(
	        model='text-embedding-3-small',
	        input=text
	    )
	    return response.data[0].embedding

	def index_document(self,text: str, doc_name: str):

	    chunks = self.chunk_text(text)

	    for i, chunk in enumerate(chunks):
	        embedding = self.embed_text(chunk)
	        self.vector_db.add(embedding, chunk, {'doc_name': doc_name, 'chunk_id': i})

	def index_study_material(self):

	    if self.vector_db.vectors:
	        return len(self.vector_db.vectors)

	    self.index_document(STUDY_MATERIAL, "study-guide")

	    return len(self.vector_db.vectors)

	def retrieve_context(self,query: str, k: int = 3) -> str:

	    self.index_study_material()

	    query_embedding = self.embed_text(query)
	    results = self.vector_db.search(query_embedding, k=k)

	    context_parts = []
	    for result in results:
	        context_parts.append(f"[From {result['metadata']['doc_name']}]:\n{result['text']}")

	    return '\n\n'.join(context_parts)

	def answer_question(self,question: str,model,system_instructions) -> str:

	    context = self.retrieve_context(question)

	    user_input = f'''Context:
			{context}
			Question: {question}'''

	    response = self.client.responses.create(
	        model=model,
	        instructions=system_instructions,
	        input=user_input
	    )

	    return response.output_text