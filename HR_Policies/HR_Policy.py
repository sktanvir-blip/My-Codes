import os
import chromadb
import google.generativeai as genai
from chromadb.utils import embedding_functions

# --- SETUP & CONFIGURATION ---
# Make sure to set your API key in your terminal: export GEMINI_API_KEY='your-key-here'
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
genai.configure(api_key=GEMINI_API_KEY)

# Using Gemini's embedding model for ChromaDB
# Replace your old gemini_ef with this:
gemini_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
    api_key=GEMINI_API_KEY,
    task_type="retrieval_document"
)

# --- STEP 1: DEFINE HR POLICY DOCUMENTS ---
POLICY_DOCUMENTS = [
    {
        "id": "policy_001",
        "text": "InnoTech Solutions provides 25 days of annual leave per calendar year. Employees can carry forward up to 5 unused leave days to the next year. Sick leave is capped at 10 days annually and requires a medical certificate if longer than two consecutive days.",
        "metadata": {"category": "Leave", "source": "Employee Handbook 2024"}
    },
    {
        "id": "policy_002",
        "text": "Our Work From Home (WFH) policy allows employees to work remotely up to 3 days per week. Eligibility is granted after the initial 3-month probation period. All WFH schedules must be approved by the department manager via the HR portal by Friday of the preceding week.",
        "metadata": {"category": "Remote Work", "source": "WFH Guidelines"}
    },
    {
        "id": "policy_003",
        "text": "The annual appraisal cycle occurs every April. Employees are rated on a scale of 1 to 5, where 5 represents exceptional performance. Salary increments are directly linked to these ratings, with Grade 4 and 5 receiving the highest percentage increases.",
        "metadata": {"category": "Appraisal", "source": "Performance Manual"}
    },
    {
        "id": "policy_004",
        "text": "InnoTech maintains a zero-tolerance policy regarding workplace harassment. Employees must protect all client data and sign a non-disclosure agreement (NDA) upon joining. Any potential conflicts of interest must be disclosed to the HR department immediately.",
        "metadata": {"category": "Conduct", "source": "Ethics Code"}
    }
]

# --- STEP 2: BUILD FUNCTIONS ---

def setup_vector_database():
    """Initializes the ChromaDB persistent client and collection."""
    client = chromadb.PersistentClient(path="./hr_policy_db")
    # We use cosine similarity as requested
    collection = client.get_or_create_collection(
        name="hr_policy_collection",
        embedding_function=gemini_ef,
        metadata={"hnsw:space": "cosine"}
    )
    return collection

def index_hr_documents(collection):
    """Indexes the policy dictionaries into ChromaDB."""
    ids = [doc["id"] for doc in POLICY_DOCUMENTS]
    texts = [doc["text"] for doc in POLICY_DOCUMENTS]
    metadatas = [doc["metadata"] for doc in POLICY_DOCUMENTS]
    
    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas
    )
    print(f"Successfully indexed {len(ids)} policy documents.")

def retrieve_hr_content(collection, query, top_k=2):
    """Retrieves relevant policy snippets based on the query."""
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )
    return results

def build_grounded_prompt(query, chunks):
    """Creates a prompt that forces the AI to use provided context."""
    # Combine the retrieved text chunks into one context string
    context = "\n\n".join(chunks['documents'][0])
    
    prompt = f"""
    You are an HR Assistant at InnoTech Solutions. Use the following pieces of internal policy 
    context to answer the employee's question. 
    
    If the context does not contain the answer, strictly state: "I'm sorry, but I don't have 
    the specific policy information to answer that. Please contact Priya directly."
    Do not make up facts or use outside knowledge.

    CONTEXT:
    {context}

    QUESTION: 
    {query}

    ANSWER:
    """
    return prompt

def generate_answer(query, chunks):
    """Calls the LLM with the RAG-grounded prompt."""
    prompt = build_grounded_prompt(query, chunks)
    model = genai.GenerativeModel('gemini-1.5-flash')
    response = model.generate_content(prompt)
    return response.text

def generate_answer_without_retrieval(query):
    """Generates an answer using only the LLM's internal memory."""
    model = genai.GenerativeModel('gemini-1.5-flash')
    response = model.generate_content(f"Answer this HR question: {query}")
    return response.text

def answer_with_rag(collection, query):
    """The full RAG execution pipeline."""
    print(f"\n--- PROCESSING QUERY: {query} ---")
    
    # 1. Retrieve
    chunks = retrieve_hr_content(collection, query)
    
    # 2. Print Retrieved Chunks for transparency
    print("\n[RETRIEVED CONTEXT]")
    for i, doc in enumerate(chunks['documents'][0]):
        source = chunks['metadatas'][0][i]['source']
        print(f"- From {source}: {doc[:100]}...")
    
    # 3. Generate
    answer = generate_answer(query, chunks)
    print(f"\n[FINAL ANSWER]\n{answer}")
    return answer

# --- STEP 3 & 4: EXECUTION ---

if __name__ == "__main__":
    # Initialize DB and Index
    hr_collection = setup_vector_database()
    index_hr_documents(hr_collection)

    # Test Queries
    queries = [
        "How many days of annual leave am I entitled to per year?",
        "Do I need manager approval before working from home?",
        "How is my salary increment decided during appraisals?"
    ]

    for q in queries:
        answer_with_rag(hr_collection, q)

    # Side-by-Side Comparison (Step 4)
    comparison_query = "What is the policy on carrying over unused leave?"
    
    print("\n" + "="*50)
    print("SIDE-BY-SIDE COMPARISON")
    print("="*50)
    
    print("\n[WITHOUT RAG - General Knowledge]")
    print(generate_answer_without_retrieval(comparison_query))
    
    print("\n[WITH RAG - Company Specific]")
    answer_with_rag(hr_collection, comparison_query)