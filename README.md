# 🚀 CSV-Based RAG Chatbot with FAISS & Ragas Evaluation
A Retrieval-Augmented Generation (RAG) System Powered by HuggingFace, FAISS, LangChain, and OpenRouter

<p align="center">

!Python !LangChain !FAISS !HuggingFace !Ragas !License

</p>

# 📌 Overview

This project implements a Retrieval-Augmented Generation (RAG) chatbot that uses CSV files as its knowledge base to provide context-aware and relevant answers to user questions.

The system combines semantic search with Large Language Models (LLMs) to retrieve relevant information from structured data before generating responses.

It uses HuggingFace embeddings for semantic representation, FAISS for efficient vector similarity search, and OpenRouter to access LLMs for answer generation.

Additionally, the project includes an evaluation pipeline powered by Ragas to assess retrieval quality and answer generation performance using established RAG evaluation metrics.

# ✨ Key Features
📂 CSV-Based Knowledge Base: Load and process structured knowledge directly from CSV files.
🧠 Semantic Search: Generate text embeddings using HuggingFace models.
⚡ Efficient Retrieval: Store and search vector embeddings using FAISS.
🤖 LLM-Powered Responses: Generate context-aware answers through OpenRouter.
📊 RAG Evaluation: Evaluate retrieval and generation quality using Ragas.
💾 Local Vector Storage: Persist the FAISS index locally.
📈 Evaluation Reports: Export evaluation metrics and results to CSV.
📑 Table of Contents
Project Overview
System Architecture
Technologies Used
Project Structure
Requirements
Installation
Environment Configuration
Knowledge Base Preparation
Running the RAG Chatbot
RAG Evaluation with Ragas
Understanding Evaluation Metrics
Possible Improvements
# 🏗️ Project Overview

The project follows a standard RAG architecture consisting of two main stages:

1. Indexing: Knowledge is loaded from a CSV file, transformed into LangChain documents, converted into embeddings, and stored in a FAISS vector database.

2. Retrieval and Generation: When a user submits a question, the system retrieves the most relevant documents and passes them as context to an LLM to generate an answer.

# 🔄 System Architecture
RAG Pipeline
text
                 KNOWLEDGE BASE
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
                        v
                 USER QUESTION
                        |
                        v
                Similarity Search
                     (Top 3)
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
                   USER RESPONSE

Evaluation Pipeline
text
                evaluation.csv
                      |
                      v
              Load Test Questions
                      |
                      v
              Execute RAG Pipeline
                      |
                      v
             Retrieve Relevant Context
                      |
                      v
                Generate Answers
                      |
                      v
                Ragas Evaluation
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
      Faithfulness  Relevancy  Context Metrics
                                  |
                                  v
                         Evaluation Results
                                  |
                                  v
                     rag_evaluation_results.csv

# 🛠️ Technologies Used
Technology	Purpose
Python	Main programming language
Pandas	CSV data processing
LangChain	RAG pipeline orchestration
HuggingFace	Text embedding generation
all-MiniLM-L6-v2	Sentence embedding model
FAISS	Vector database and similarity search
OpenRouter	LLM API provider
Ragas	RAG evaluation framework
Datasets	Evaluation dataset preparation
OpenAI SDK	API client for OpenRouter integration
# 📁 Project Structure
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
├── requirements.txt
└── README.md

# File Descriptions
File / Directory	Description
knowledge.csv	Main knowledge base containing questions and answers.
evaluation.csv	Evaluation dataset containing test questions and reference answers.
main.py	Main RAG chatbot application.
evaluate_rag.py	Evaluation script using Ragas.
faiss_index/	Locally persisted FAISS vector database.
rag_evaluation_results.csv	Exported evaluation results and metric scores.
.env	Environment variables and API credentials.
.gitignore	Files and directories excluded from Git.
requirements.txt	Python project dependencies.
⚙️ Requirements

Before getting started, make sure you have:

Python 3.10 or newer (check compatibility with your installed package versions).
An OpenRouter API key.
An active internet connection for API calls and downloading the embedding model.
# 🚀 Installation
Step 1: Clone the Repository
bash
git clone https://github.com/mehdi-pour-samimi/rag_for_inif.git

cd rag_for_inif

Step 2: Create a Virtual Environment
bash
python -m venv venv


## Activate the environment:

Windows:

bash
venv\Scripts\activate


Linux / macOS:

bash
source venv/bin/activate

Step 3: Install Dependencies
bash
pip install pandas python-dotenv
pip install langchain langchain-core
pip install langchain-community
pip install langchain-huggingface
pip install langchain-openrouter
pip install sentence-transformers
pip install faiss-cpu
pip install ragas datasets openai


Alternatively, install all dependencies from the requirements file:

bash
pip install -r requirements.txt


To generate or update the requirements file:

bash
pip freeze > requirements.txt

# 🔐 Environment Configuration

Create a .env file in the root directory of the project.

Add your OpenRouter API key:

env
OPENROUTER_API_KEY=your_openrouter_api_key


You can obtain an API key from:

🔗 https://openrouter.ai/

Configure .gitignore

Make sure sensitive information and unnecessary files are excluded from version control.

gitignore
.env
venv/
__pycache__/
*.pyc
faiss_index/


Important: Never commit your API keys or other sensitive credentials to GitHub.

# 📚 Knowledge Base Preparation

The chatbot uses a CSV file as its primary knowledge source.

Each row represents an individual knowledge item. The application converts CSV rows into LangChain documents containing relevant information, such as category, question, and answer.

# Example structure:

category,question,answer
میز خدمت و پذیرش,شرکت‌های غیردانش‌بنیان از چه خدماتی می‌توانند استفاده کنند؟,پاسخ: صندوق نوآوری و شکوفایی بر اساس اسناد بالادستی به صورت مستقیم صرفاً امکان ارائه خدمات به شرکت‌های دانش‌بنیان را دارد. حمایت از شرکت‌های غیردانش‌بنیان (از جمله شرکت‌های فناور، خلاق و ...) از مسیرهای زیر امکان‌پذیر است: 1. دریافت خدمات از صندوق‌های پژوهش و فناوری (لیست صندوق‌های پژوهش و فناوری در سایت www.rtfunds.ir ) 2. استفاده از مدل هم‌سرمایه‌گذاری صندوق نوآوری (مشارکت غیر مستقیم) از طریق صندوق‌های پژوهش و فناوری دانش‌بنیان 3‌ استفاده از خدمت فروش اقساطی (لیزینگ / استصناع ی اسفارش ساخت) به عنوان خریدار محصول دانش‌بنیان 4. حضور رایگان در رویدادهای تبادل فناوری که توسط صندوق نوآوری برگزار می‌شود.
میز خدمت و پذیرش,سقف میزان تسهیلات برای شرکت‌های دانش‌بنیان بر چه اساسی تعیین می‌شود؟,"پاسخ: میزان تسهیلات قابل ارائه به شرکت‌های دانش‌بنیان بر اساس طرح پیشنهادی, ظرفیت فنی, بازار، اقتصادی و مالی-اعتباری شرکت‌ها تعیین می‌گردد و نوع دانش‌بنیانی شرکت محدودیتی را ایجاد نمی‌کند."
میز خدمت و پذیرش,شركت دانش بنيان به چه شركتی گفته می شود؟,پاسخ: شرکت‌هایی که توسط کارگروه ارزیابی و تشخیص صلاحیت شرکت‌های دانش‌بنیان معاونت علمی و فناوری ریاست جمهوری ارزیابی و بر اساس «آئين‌نامه تشخيص شركت‌ها و موسسات دانش‌بنيان»، شاخص‌های عمومی و اختصاصی آئین نامه را احراز نمايند. استقرار شرکت در پارک‌های علم و فناوری یا مراکز رشد به معنی دانش‌بنیان بودن شرکت نیست.

The CSV structure should match the columns expected by main.py.

# 🤖 Running the RAG Chatbot

Start the application by executing:

bash
python main.py


The application performs the following operations:

Loads the knowledge base from knowledge.csv.
Converts CSV rows into LangChain documents.
Generates embeddings using all-MiniLM-L6-v2.
Creates a FAISS vector database.
Saves the vector database locally.
Retrieves the three most similar documents for each user question.
Constructs a RAG prompt using the retrieved context.
Sends the prompt to an LLM through OpenRouter.
Generates and displays the final answer.
# 🔎 Retrieval Configuration

The current implementation retrieves the three most relevant documents:

python
results = vectorstore.similarity_search(
    question,
    k=3
)


The k=3 parameter specifies the number of documents returned by the similarity search.

You can experiment with different values of k to investigate how retrieval configuration affects answer quality.

# 📊 RAG Evaluation with Ragas

Evaluating a RAG system is essential for understanding how effectively it retrieves relevant information and generates accurate answers.

This project uses Ragas to evaluate the chatbot across four important metrics:

Metric	Description
Faithfulness	Measures whether the generated answer is supported by the retrieved context.
Answer Relevancy	Measures whether the generated answer addresses the user's question.
Context Precision	Measures whether relevant documents are ranked above irrelevant documents.
Context Recall	Measures whether the retrieved context contains the information needed to answer the question.
Step 1: Prepare the Evaluation Dataset

Create an evaluation.csv file containing test questions and independently verified reference answers.


Important: The reference column must contain independently verified correct answers.

Do not use chatbot-generated answers as reference answers.

For a more reliable evaluation dataset, include different types of questions:

Direct factual questions.
Questions with different wording.
Questions requiring multiple pieces of information.
Questions whose answers are not present in the knowledge base.

Start with approximately 20 representative test questions and expand the dataset over time.

Step 2: Return Retrieved Contexts from the RAG Function

The evaluation pipeline needs access to both the generated answer and the retrieved documents.

Therefore, the RAG function should return:

The original user question.
The generated answer.
The retrieved document contents.

This allows Ragas to evaluate both retrieval and answer generation quality.

Step 3: Configure the Evaluation LLM

Ragas uses an LLM as an evaluator (LLM-as-a-Judge) to assess generated answers and retrieved documents.

The evaluation model can be different from the model used by the chatbot.

# Example configuration using OpenRouter:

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

The evaluation script loads the test dataset, runs each question through the RAG application, and calculates the four evaluation metrics.

The asynchronous scoring methods used in this implementation are:

Faithfulness

python
await faithfulness.ascore(
    response=answer,
    retrieved_contexts=contexts
)


Answer Relevancy

python
await answer_relevancy.ascore(
    user_input=question,
    response=answer
)


Context Precision

python
await context_precision.ascore(
    user_input=question,
    retrieved_contexts=contexts,
    reference=reference
)


Context Recall

python
await context_recall.ascore(
    user_input=question,
    retrieved_contexts=contexts,
    reference=reference
)


The results are collected and exported to:

text
rag_evaluation_results.csv


See evaluate_rag.py for the complete evaluation implementation.

Step 6: Execute the Evaluation Pipeline

Run:

bash
python evaluate_rag.py


The script performs the following operations:

Loads evaluation.csv.
Runs each test question through the RAG pipeline.
Retrieves relevant documents.
Generates an answer using the configured LLM.
Calculates the four Ragas evaluation metrics.
Calculates average metric scores.
Exports individual evaluation results to a CSV file.
# 📈 Understanding Evaluation Metrics

All four evaluation metrics generally range from 0 to 1, where a higher score indicates better performance for the corresponding metric.

Example Evaluation Results

The following scores are hypothetical and are provided only to illustrate how evaluation results can be interpreted.

Metric	Example Score
Faithfulness	0.92
Answer Relevancy	0.89
Context Precision	0.58
Context Recall	0.62
1. Faithfulness

Measures whether the generated answer is supported by the retrieved documents.

A low score may indicate hallucinations or unsupported claims.

Possible improvements:

Improve the system prompt.
Remove irrelevant retrieved documents.
Provide clearer context.
Instruct the LLM not to invent information.
2. Answer Relevancy

Measures whether the generated answer addresses the user's question.

A low score may indicate irrelevant, incomplete, or unnecessarily verbose responses.

Possible improvements:

Improve prompt instructions.
Optimize the question-answering process.
Experiment with different LLMs.
Encourage concise and focused answers.
3. Context Precision

Measures the relevance and ranking quality of retrieved documents.

A low score may indicate that FAISS retrieves too many irrelevant documents or ranks useful documents poorly.

Possible improvements:

Experiment with different embedding models.
Adjust the number of retrieved documents (k).
Improve document content and structure.
Experiment with metadata filtering.
Consider reranking retrieved documents.
4. Context Recall

Measures whether the retrieved context contains the information required to answer the question.

A low score may indicate that relevant information is missing from the retrieved documents.

Possible improvements:

Improve knowledge base coverage.
Optimize document representation.
Experiment with different chunking strategies.
Increase the number of retrieved documents.
Test alternative embedding models.
💡 Possible Improvements

Several enhancements could further improve the performance and scalability of this project:

Hybrid Search: Combine semantic search with keyword-based retrieval.
Reranking: Use a reranking model to improve document relevance.
Advanced Embeddings: Experiment with more powerful embedding models.
Metadata Filtering: Filter documents based on categories or other metadata.
Conversation Memory: Add conversational context to support multi-turn interactions.
User Interface: Build a web interface using Streamlit or Gradio.
Performance Optimization: Cache embeddings and reuse persisted FAISS indexes.
Expanded Evaluation: Compare different embedding models, retrieval configurations, and LLMs using Ragas.
# 🎯 Project Goals

The main goals of this project are:

Understand the fundamentals of Retrieval-Augmented Generation.
Build a practical RAG application using structured CSV data.
Explore semantic search and vector databases.
Integrate external LLM APIs through OpenRouter.
Evaluate RAG performance using Ragas.
Identify weaknesses in retrieval and answer generation through quantitative metrics.
👨‍💻 Author

Mehdi Pour Samimi

GitHub: @mehdi-pour-samimi

⭐ If you find this project useful, consider giving it a star!