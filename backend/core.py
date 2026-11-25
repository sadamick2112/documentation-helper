import os # for env vars
from typing import Any, Dict

from dotenv import load_dotenv

# LLM agent used for retrieval
from langchain.agents import create_agent   
# entry point to using chat models in LangChain
from langchain.chat_models import init_chat_model
# message for passing the result of executing a tool back to a model
# each agent uses this tool message for returning results
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings

# 1. Get environment variables
load_dotenv()

# 2. Initialize embeddings model (must be same as ingestion.py) which we will use to decipher the vectors from the VectorStore
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# 3. Initialize VectorStore and specify the same embeddings that were used during ingestion
vectorstore = PineconeVectorStore(
    index_name="langchain-docs", embedding=embeddings
)

# 4. Initialize chat model - initialize a chat model from any supported provider using a unified LangChain interface
model = init_chat_model("gpt-5.2", model_provider="openai")


# HumanMessages is when human gives a prompt
# AIMessage contain Tool Calls
# ToolMessage is when a Tool called by the AI gives a result message

# 5. Define a tool that will be used by the LLM to do the semantic search and get stored embeddings
# We define the tool with "content_and_artifact" because it will return 2 values (content and artifact) versus just content
@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve relevant documentation to help answer user queries about LangChain"""
    # REMEMBER: the above comment is used by the LLM when selecting a Tool due to the @tool decorator

    # Gets a retriever from vector store and invokes it to perform similarity search with the query to get the top 4 results
    retrieved_docs = vectorstore.as_retriever().invoke(query, k=4)

    # 6. loop over retrieved docs and create the context to feed back to the model using "Source" and "Content" fields
    serialized = "\n\n".join(
        (f"Source: {doc.metadata.get('source', 'Unknown')}\n\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )

    # 7. Return both serialized content and raw documents - REMEMBER: response_format=content_and_artifact
    return serialized, retrieved_docs


def run_llm(query: str) -> Dict[str, Any]:
    """Run the RAG pipeline to answer a query using retrieved documentation.

    Args:
        query: The user's question
    
    Returns:
        Dictionary containing:
            - answer: The generated answer
            - context: List of retrieved documents
    """
    system_prompt = (
        "You are a helpful AI assistant that answers questions about LangChain documentation. "
        "You have access to a tool that retrieves relevant documentation. "
        "Use the tool to find relevant information before answering questions. "
        "Always cite the sources you use in your answers. "
        "If you cannot find the answer in the retrieved documentation, say so."
    )
    # The "if you cannot find" is important so the LLM is not allowed to hallucinate

    agent = create_agent(model, tools=[retrieve_context], system_prompt=system_prompt)

    # Build messages list
    messages = [{"role": "user", 
                 "content": query}]

    # Invoke the agent with the query/prompt in a user role
    response = agent.invoke({"messages": messages})

    # Extract the answer fromn the last AI message
    answer = response["messages"][-1].content

    # Now return the documents that helped the agent answer the question to build trust with the user
    # Extract context documents from ToolMessage artifactrs
    context_docs = []
    for message in response["messages"]:
        # Check if this is a ToolMessage with artifact
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            # The artifact should contain the list of Document objects
            context_docs.extend(message.artifact)
    return {
        "answer": answer, 
        "context": context_docs
    }

if __name__ == "__main__":
    result = run_llm(query = "What are deep agents?")
    print(result)
