from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import os
from PIL import Image
import pytesseract
from pdf2image import convert_from_path
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import torch

class RAGSystem:
    def __init__(self, pdf_path):
        """
        Initialize the RAG system with the given PDF path.
        Extracts content, creates embeddings, and sets up the LLM.
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        self.pdf_path = pdf_path
        self.chunks = []
        self.index = None
        self.embedder = None
        self.tokenizer = None
        self.model = None
        
        self.extract_content()
        self.create_embeddings()
        self.setup_llm()

    def extract_content(self):
        """
        Extract text and visual descriptions from the PDF.
        Uses OCR for text (including handwritten in English and Malayalam) and VLM for image captions (e.g., charts/graphs).
        """
        # Convert PDF pages to images (handles scanned PDFs)
        images = convert_from_path(self.pdf_path)
        
        extracted_text = ''
        visual_descriptions = ''
        
        # Load VLM for image captioning (handles charts, graphs, visuals)
        captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base", device=-1)  # CPU
        
        for idx, img in enumerate(images):
            # OCR with Tesseract: supports English + Malayalam, attempts handwritten
            # Note: For better handwritten recognition, specialized models could be fine-tuned, but using base Tesseract here
            page_text = pytesseract.image_to_string(img, lang='eng+mal')
            extracted_text += f"Page {idx+1}:\n{page_text}\n\n"
            
            # Caption the entire page image to describe visuals like charts/graphs
            caption = captioner(img)[0]['generated_text']
            visual_descriptions += f"Page {idx+1} Visual Description: {caption}\n\n"
        
        # Combine extracted text and visual descriptions
        full_content = extracted_text + visual_descriptions
        
        # Chunk the content into manageable pieces for embedding
        self.chunks = self._chunk_text(full_content)

    def _chunk_text(self, text, chunk_size=500):
        """
        Simple text chunking by character length with overlap.
        """
        chunks = []
        overlap = 100  # Overlap for context
        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i:i + chunk_size]
            chunks.append(chunk)
        return chunks

    def create_embeddings(self):
        """
        Create embeddings for chunks and store in FAISS vector DB.
        """
        # Load embedding model (small, CPU-friendly)
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
        
        # Generate embeddings
        embeddings = self.embedder.encode(self.chunks, convert_to_tensor=False)
        embeddings = np.array(embeddings).astype('float32')
        
        # Setup FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)

    def setup_llm(self):
        """
        Setup the LLM for generation (CPU-only).
        Using Qwen2-0.5B-Instruct: Small (~0.5B params), instruction-tuned, suitable for RAG Q&A.
        """
        model_name = "Qwen/Qwen2-0.5B-Instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,  # Half-precision for lower memory
            low_cpu_mem_usage=True      # Optimize loading
        )
        self.model.eval()  # Set to evaluation mode
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def retrieve(self, query, k=3):
        """
        Retrieve top-k relevant chunks using FAISS.
        """
        query_embed = self.embedder.encode([query], convert_to_tensor=False)
        query_embed = np.array(query_embed).astype('float32')
        
        distances, indices = self.index.search(query_embed, k)
        
        relevant_chunks = [self.chunks[idx] for idx in indices[0] if idx < len(self.chunks)]
        return '\n\n'.join(relevant_chunks)

    def generate_answer(self, query):
        """
        Generate answer using RAG: retrieve context and prompt LLM.
        """
        context = self.retrieve(query)
        
        # Use chat template for instruction-tuned model
        messages = [
            {"role": "system", "content": "You are a helpful assistant. Answer the question based only on the provided context. Be concise and accurate."},
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {query}"}
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        # Tokenize and generate
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.1,
                repetition_penalty=1.2,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract the assistant's response (after the last user message)
        answer = answer.split(messages[-1]["content"])[-1].strip()
        answer = answer.split("assistant")[-1].strip() if "assistant" in answer else answer
        
        return answer

app = FastAPI()

rag = None

class Query(BaseModel):
    query: str

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global rag
    path = "/tmp/uploaded.pdf"
    with open(path, "wb") as f:
        f.write(await file.read())
    rag = RAGSystem(path)
    return {"status": "ok"}

@app.post("/query")
async def query(q: Query):
    global rag
    if rag is None:
        return {"error": "Upload PDF first"}
    ans = rag.generate_answer(q.query)
    return {"answer": ans}