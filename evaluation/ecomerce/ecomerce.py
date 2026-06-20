from openai import OpenAI
from typing import List, Dict
import chromadb

# 1. Creating an OpenAI client.
openai_client = OpenAI()

# 2. Defining embedding and llm model.
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-5.4"

# 3. Sample policy documents.
POLICY_DOCUMENTS = [
    {
        "id": "return_policy_1",
        "text": (
            "Customers can return eligible products within 30 days of delivery. "
            "Products must be unused, undamaged, and in original packaging. "
            "Digital products, opened personal care items, and perishable goods "
            "are not eligible for return."
        ),
        "metadata": {
            "category": "returns",
            "source": "return_policy"
        }
    },
    {
        "id": "refund_policy_1",
        "text": (
            "Refunds are processed after the returned product passes quality check. "
            "Refunds to cards, UPI, and net banking usually take 5 to 7 business days. "
            "COD refunds require bank details and may take 7 to 10 business days."
        ),
        "metadata": {
            "category": "refunds",
            "source": "refund_policy"
        }
    },
    {
        "id": "shipping_policy_1",
        "text": (
            "Standard shipping takes 3 to 5 business days. "
            "Express shipping takes 1 to 2 business days and may include additional charges. "
            "Orders above ₹999 are eligible for free standard shipping. "
            "Remote pin codes may take 5 to 8 business days."
        ),
        "metadata": {
            "category": "shipping",
            "source": "shipping_policy"
        }
    },
    {
        "id": "warranty_policy_1",
        "text": (
            "Electronics come with a 1-year manufacturer warranty. "
            "Warranty covers manufacturing defects only. "
            "Accidental damage, liquid damage, and physical breakage are not covered. "
            "Dead-on-arrival products must be reported within 7 days of delivery."
        ),
        "metadata": {
            "category": "warranty",
            "source": "warranty_policy"
        }
    },
    {
        "id": "cancellation_policy_1",
        "text": (
            "Customers can cancel an order before it is shipped. "
            "Once the order has been shipped, cancellation is not allowed. "
            "Customers may refuse delivery or request a return after delivery "
            "if the product is eligible under the return policy."
        ),
        "metadata": {
            "category": "cancellation",
            "source": "cancellation_policy"
        }
    }
]

# 4. Create embeddings.
def create_embeddings(text: List[str]) -> List[List[float]]:
    responses = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )

    # embeddings = []
    # for item in responses.data:
    #     embeddings.append(item.embedding)
    embeddings = [item.embedding for item in responses.data]

    return embeddings

# 5. Setup Vector DB (ChromaDB)
def setup_vector_db():
    chroma_client = chromadb.PersistentClient(path="./chroma_policy_db")

    collection = chroma_client.get_or_create_collection(
        name="ecommerce_policy_collection"
    )

    return collection

# 6. Store documents in Vector DB
def store_documents_in_vetor_db(collection):
    # ids = []
    # for document in POLICY_DOCUMENTS:
    #     ids.append(document["id"])
    ids = [document["id"] for document in POLICY_DOCUMENTS]
    documents = [document["text"] for document in POLICY_DOCUMENTS]
    metadatas = [document["metadata"] for document in POLICY_DOCUMENTS]

    # documents = [doc1, doc2, doc3, doc4, doc5]
    # embeddings = [embedding1, embedding2, embedding3, embedding4, embedding5]
    embeddings = create_embeddings(documents)

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

# results = {"documents" : [[doc5, doc8, doc10], [id5, id8, id10], [metadatas], [embeddings]] ...................}

# 7. Retriever Component.
def retrieve_policy_content(query: str, collection, top_k: int = 3):
    # query embedding
    # [X, Y, Z, P] => [[], [], [], []]
    # [X] => [[]]
    # create_embeddings([query]) => List of embeddings
    query_embedding = create_embeddings([query])[0]

    # Similarity Search
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    
    return results["documents"][0]

# 8. Building prompt for the LLM to generate the final answer.
def build_prompt(query: str, retrieved_documents):
    context = ""
    number_of_retriever_documents = len(retrieved_documents)
    for index in range(0, number_of_retriever_documents):
        document = retrieved_documents[index]

        context += f"Policy document {index} | {document}\n" 
        
    prompt = f"""
You are a helpful customer support assistant for an e-commerce company.

Answer the customer's question using ONLY the policy context provided below.

Rules:
1. Do not make up policy details.
2. If the answer is not present in the context, say:
   "I do not have enough information in the provided policy documents."
3. Keep the answer simple, clear, and customer-friendly.
4. Mention important conditions or exceptions if they are present in the context.

Policy Context:
{context}

Customer Question:
{query}

Final Answer:
"""

    return prompt

# 9. Generate the final answer using the context.
def generate_answer(query: str, retrieved_documents):
    
    prompt = build_prompt(query, retrieved_documents)

    response = openai_client.responses.create(
        model=LLM_MODEL,
        input=prompt
    )

    return response.output_text

# 10. Resolve the user query with RAG.
# Retrieval + Generation
def answer_with_rag(query: str, collection, top_k: int = 3):
    retrieved_documents = retrieve_policy_content(query, collection, top_k)

    answer = generate_answer(query, retrieved_documents)

    return answer

def answer_without_rag(query: str):
    # Call llm to get the answer
    response = openai_client.responses.create(
        model=LLM_MODEL,
        input=query
    )

    return response.output_text

def main():
    collection = setup_vector_db()

    store_documents_in_vetor_db(collection)

    user_query = "When will I get my refund?"

    answer_without_rag = answer_without_rag(user_query)

    print("Answer without RAG: ", answer_without_rag)

    answer_with_rag = answer_with_rag(user_query, collection)

    print("Answer with RAG: ", answer_with_rag)

