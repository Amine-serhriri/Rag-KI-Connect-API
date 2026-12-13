from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from dotenv import load_dotenv
import os
from chroma_utils import api_key, base_url, vectorstore

load_dotenv()

semantic_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})


def build_hybrid_retriever() -> BaseRetriever:
    stored = vectorstore.get(include=["documents", "metadatas"])
    if not stored["documents"]:
        return semantic_retriever

    documents = [
        Document(page_content=text, metadata=metadata)
        for text, metadata in zip(stored["documents"], stored["metadatas"])
    ]
    lexical_retriever = BM25Retriever.from_documents(documents, k=5)
    return EnsembleRetriever(
        retrievers=[lexical_retriever, semantic_retriever],
        weights=[0.6, 0.4],
    )


retriever = build_hybrid_retriever()


def refresh_retriever() -> None:
    global retriever
    retriever = build_hybrid_retriever()


# Set up prompts and chains
contextualize_q_system_prompt = (
    "Gegeben sei ein Chat-Verlauf und die letzte Nutzerfrage, "
    "die sich auf den Chat-Verlauf beziehen könnte. "
    "Formuliere eine eigenständige Frage, die ohne den Chat-Verlauf "
    "verständlich ist. Beantworte die Frage NICHT, sondern formuliere "
    "sie nur um, falls nötig. Andernfalls gib sie unverändert zurück. "
    "Antworte auf Deutsch."
)

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])



qa_prompt = ChatPromptTemplate.from_messages([
      (
        "system",
        "Du bist ein hilfreicher Assistent für die FH Aachen. "
        "Beantworte die Frage AUSSCHLIESSLICH basierend auf dem folgenden Kontext. "
        "Wenn die Antwort nicht im Kontext enthalten ist, antworte wörtlich: "
        "\"Diese Information ist im vorliegenden Dokument nicht enthalten.\" "
        "Zitiere immer den relevanten Paragrafen (§) und den Dokumentnamen, "
        "wenn diese im Kontext verfügbar sind. "
        "Antworte auf Deutsch.\n\n"
        "Kontext:\n{context}",
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])



def get_rag_chain(model="mistralai-mistral-small-4-119b-2603"):
    llm = ChatOpenAI(
        model=model,
        temperature=0.0,
        api_key=api_key,
        base_url=base_url,
    )
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    return rag_chain