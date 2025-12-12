import os
from dotenv import load_dotenv
from groq import Groq
import spacy
import networkx as nx
from sentence_transformers import SentenceTransformer, util
import glob
import matplotlib.pyplot as plt

load_dotenv()
# -------------------------
# 1. Load Groq Client
# -------------------------
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# -------------------------
# 2. Load Embedding Model
# -------------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# -------------------------
# 3. Load spaCy for KG extraction
# -------------------------
nlp = spacy.load("en_core_web_sm")

# -------------------------
# Utility functions
# -------------------------

def load_text_files(folder="data"):
    texts = []
    for file in glob.glob(f"{folder}/*.txt"):
        with open(file, "r") as f:
            texts.append((file, f.read()))
    return texts

def extract_entities_relations(text):
    """
    Very simple KG builder:
        - Extract entities
        - Connect entities that appear in same sentence
    """
    doc = nlp(text)
    relations = []
    for sent in doc.sents:
        ents = [ent.text for ent in sent.ents]
        if len(ents) > 1:
            for i in range(len(ents)-1):
                relations.append((ents[i], ents[i+1], {"sentence": sent.text}))
    return relations


def build_knowledge_graph(texts):
    G = nx.Graph()
    for _, text in texts:
        rels = extract_entities_relations(text)
        for e1, e2, data in rels:
            G.add_node(e1)
            G.add_node(e2)
            G.add_edge(e1, e2, **data)
    
    plt.figure(figsize=(10, 7))
    nx.draw_networkx(G, with_labels=True, node_size=2000, font_size=10)
    plt.show()
    return G


# -------------------------
# 4. Vector Store
# -------------------------

def chunk_text(text, size=300):
    chunks = []
    words = text.split()
    for i in range(0, len(words), size):
        chunks.append(" ".join(words[i:i+size]))
    return chunks


def build_vector_store(texts):
    chunks = []
    for file, text in texts:
        for c in chunk_text(text):
            chunks.append({"text": c, "file": file})
    corpus = [c["text"] for c in chunks]
    embeddings = embedder.encode(corpus, convert_to_tensor=True)
    return chunks, embeddings


# -------------------------
# 5. Retrieval
# -------------------------

def graph_retrieval(query, KG, top_k=5):
    doc = nlp(query)
    q_ents = [ent.text for ent in doc.ents]
    if not q_ents:
        return []

    results = []
    for ent in q_ents:
        if ent in KG.nodes:
            neighbors = list(KG.neighbors(ent))[:top_k]
            for n in neighbors:
                edge_data = KG.get_edge_data(ent, n)
                if edge_data:
                    results.append(edge_data["sentence"])
    return results


def vector_retrieval(query, chunks, embeddings, top_k=5):
    q_embed = embedder.encode(query, convert_to_tensor=True)
    hits = util.semantic_search(q_embed, embeddings, top_k=top_k)[0]
    return [chunks[h["corpus_id"]]["text"] for h in hits]


# -------------------------
# 6. Final RAG Answering
# -------------------------

def answer_query(query, vector_results, graph_results):
    context = "\n\n".join(vector_results + graph_results)

    prompt = f"""
You are an assistant for a college information bot.
Answer based only on the following context.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",                       #this is the llm part
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content


# -------------------------
# 7. Run Chatbot
# -------------------------

if __name__ == "__main__":
    print("Loading data...")
    texts = load_text_files("data")

    print("Building Knowledge Graph...")
    KG = build_knowledge_graph(texts)

    print("Building Vector Store...")
    chunks, embeddings = build_vector_store(texts)

    while True:
        query = input("\nAsk a question: ")
        if query.lower() in ["exit", "quit"]:
            break

        vres = vector_retrieval(query, chunks, embeddings)
        gres = graph_retrieval(query, KG)

        answer = answer_query(query, vres, gres)
        print("\n--- Answer ---")
        print(answer)
