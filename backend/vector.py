from typing import List
import numpy as np 

class SimpleVectorDB:

	def __init__(self):

		self.vectors = []
		self.texts = []
		self.metadata = []

	def add(self,vector: List[float], text:str, meta:dict):

		self.vectors.append(np.array(vector))
		self.texts.append(text)
		self.metadata.append(meta)

	def search(self,query_vector:List[float],k:int =5):

		if not self.vectors:

			return []

		query = np.array(query_vector)
		similarities = []

		for vec in self.vectors:
			similarity = np.dot(query,vec) / (np.linalg.norm(query) * np.linalg.norm(vec))
			similarities.append(similarity)

		top_k = np.argsort(similarities)[-k:][::-1]
		results = []

		for idx in top_k:
			results.append(
				{
				'text': self.texts[idx], 
				'metadata': self.metadata[idx],
                'score': float(similarities[idx])
                })

		return results
		
