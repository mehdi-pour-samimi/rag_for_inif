CSV-Based RAG Chatbot with FAISS and Ragas Evaluation

A Retrieval-Augmented Generation (RAG) chatbot that uses CSV data as its knowledge base, HuggingFace embeddings for semantic search, FAISS for vector storage, and OpenRouter for LLM-powered answers.

The project also includes an evaluation pipeline using Ragas to measure retrieval quality and answer generation performance.

1. Project Overview

This project implements a simple RAG architecture:

Load knowledge from a CSV file.
Convert CSV rows into LangChain documents.
Generate embeddings using HuggingFace.
Store embeddings in a FAISS vector database.
Retrieve relevant documents based on user questions.
Generate answers using an LLM through OpenRouter.
Evaluate the RAG pipeline using Ragas.
Architecture
text
                knowledge.csv
                     |
                     v
              Load CSV Data
                     |
                     v
             Create Documents
                     |
                     v
          HuggingFace Embeddings
                     |
                     v
               FAISS Index
                     |
                     |
User Question ------+
       |
       v
Similarity Search (Top 3)
       |
       v
Retrieved Documents
       |
       v
    RAG Prompt
       |
       v
  OpenRouter LLM
       |
       v
  Generated Answer
       |
       v
  User Response

2. Technologies Used
Technology	Purpose
Python	Main programming language
Pandas	CSV data processing
LangChain	RAG pipeline orchestration
HuggingFace	Text embeddings
all-MiniLM-L6-v2	Embedding model
FAISS	Vector database
OpenRouter	LLM API provider
Ragas	RAG evaluation
Datasets	Evaluation dataset preparation
3. Project Structure
text
rag-project/
│
├── knowledge.csv
├── evaluation.csv
│
├── main.py
├── evaluate_rag.py
│
├── faiss_index/
│
├── rag_evaluation_results.csv
│
├── .env
├── .gitignore
└── README.md

Files Description
knowledge.csv: Main knowledge base containing questions and answers.
evaluation.csv: Test dataset containing evaluation questions and reference answers.
main.py: Main RAG chatbot application.
evaluate_rag.py: Evaluation script using Ragas.
faiss_index/: Locally saved FAISS vector database.
rag_evaluation_results.csv: Evaluation results and metric scores.
.env: Environment variables and API credentials.
4. Requirements
Python 3.10 or newer (check compatibility with your installed package versions).
An OpenRouter API key.
Internet connection for API calls and downloading the embedding model.
5. Installation
Step 1: Clone the repository
bash
git clone https://github.com/mehdi-pour-samimi/rag_for_inif
cd rag-project

Step 2: Create a virtual environment
bash
python -m venv venv


Activate it.

Windows:

bash
venv\Scripts\activate


Linux / macOS:

bash
source venv/bin/activate

Step 3: Install dependencies
bash
pip install pandas python-dotenv
pip install langchain langchain-core
pip install langchain-community
pip install langchain-huggingface
pip install langchain-openrouter
pip install sentence-transformers
pip install faiss-cpu
pip install ragas datasets openai


It is recommended to save your installed dependencies:

bash
pip freeze > requirements.txt


For future installations:

bash
pip install -r requirements.txt

6. Configure Environment Variables

Create a .env file in the project root:

env
OPENROUTER_API_KEY=your_openrouter_api_key


Get an API key from:

https://openrouter.ai/

Add the following to .gitignore:

gitignore
.env
venv/
__pycache__/
*.pyc

7. Prepare the Knowledge Base



Each row represents a knowledge item.

The application converts every row into a document containing its category, question, and answer.

8. Run the RAG Application

Run:

bash
python main.py


The application performs the following operations:

Loads the CSV file.
Creates LangChain documents.
Generates embeddings using all-MiniLM-L6-v2.
Creates a FAISS vector database.
Saves the database locally.
Retrieves the three most similar documents for each user question.
Sends the retrieved context to the LLM.
Displays the generated answer.
Example Interaction
text

----------------------------------------------

Retrieval Configuration

The current application uses:

python
results = vectorstore.similarity_search(
    question,
    k=3
)


The k=3 parameter means that the retriever returns the three most similar documents.

You can experiment with different values to investigate retrieval performance.

9. RAG Evaluation with Ragas

Evaluation measures how well the RAG application retrieves information and generates answers.

The evaluation pipeline uses four metrics:

Metric	Description
Faithfulness	Measures whether the generated answer is supported by retrieved context.
Answer Relevancy	Measures whether the generated answer addresses the user's question.
Context Precision	Measures whether relevant documents are ranked above irrelevant documents.
Context Recall	Measures whether the retrieved context contains the information needed to answer the question.


Important: The reference column must contain independently verified correct answers.

Do not use the generated chatbot answers as reference answers.

Include different types of questions:

Direct questions.
Questions with different wording.
Questions requiring multiple pieces of information.
Questions whose answers are not present in the knowledge base.

Start with approximately 20 representative test questions and expand the dataset over time.

Step 2: Return Retrieved Contexts from the RAG Function

The evaluation system needs access to the retrieved documents, not just the generated answer.

Step 3: Configure the Evaluation LLM

Ragas uses an LLM as a judge to evaluate the generated answers and retrieved documents.

The evaluation model can be different from the model used by the chatbot.

Example configuration using OpenRouter:

python
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory

load_dotenv()

judge_client = AsyncOpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

judge_llm = llm_factory(
    "openai/gpt-4o-mini",
    client=judge_client
)


Make sure your selected OpenRouter model is available and supports the structured output operations required by your installed Ragas version.

Step 4: Initialize Ragas Metrics

Using the Ragas collections API:

python
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)

faithfulness = Faithfulness(
    llm=judge_llm
)

answer_relevancy = AnswerRelevancy(
    llm=judge_llm
)

context_precision = ContextPrecision(
    llm=judge_llm
)

context_recall = ContextRecall(
    llm=judge_llm
)

Step 5: Run the Evaluation

The evaluation script loads the test dataset, runs each question through the RAG application, and calculates the four metrics.

For the example implementation, the asynchronous scoring methods are:

python
await faithfulness.ascore(
    response=answer,
    retrieved_contexts=contexts
)

await answer_relevancy.ascore(
    user_input=question,
    response=answer
)

await context_precision.ascore(
    user_input=question,
    retrieved_contexts=contexts,
    reference=reference
)

await context_recall.ascore(
    user_input=question,
    retrieved_contexts=contexts,
    reference=reference
)


The results are collected and exported to:

text
rag_evaluation_results.csv


See evaluate_rag.py for the complete evaluation implementation.

Step 6: Run Evaluation
bash
python evaluate_rag.py


The script:

Loads evaluation.csv.
Runs each question through the RAG pipeline.
Retrieves the relevant documents.
Generates an answer.
Calculates the four evaluation metrics.
Calculates average metric scores.
Exports the results to a CSV file.
10. Understanding Evaluation Results

All four metrics generally range from 0 to 1.

A score closer to 1 indicates better performance for that metric.

Example of hypothetical evaluation results:

Metric	Example Score
Faithfulness	0.92
Answer Relevancy	0.89
Context Precision	0.58
Context Recall	0.62

These are illustrative scores, not actual project results.

Faithfulness

Measures whether the generated answer is supported by retrieved documents.

A low score may indicate hallucinations or unsupported claims.

Possible improvements:

Improve the system prompt.
Remove irrelevant retrieved documents.
Provide clearer context.
Instruct the LLM not to invent information.
Answer Relevancy

Measures whether the answer addresses the user's question.

A low score may indicate irrelevant or incomplete responses.


Measures the relevance and ranking quality of retrieved documents.

A low score may indicate that FAISS retrieves too many irrelevant documents.

Possible

