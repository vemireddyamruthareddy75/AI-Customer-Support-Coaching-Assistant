
# AI Customer Support Coach 🤖

An AI-powered customer support training platform designed to help support representatives practice customer interactions, retrieve company policy information, and review previous training sessions.

## 🚀 Overview

AI Customer Support Coach combines conversational AI, multi-agent workflows, and Retrieval-Augmented Generation (RAG) to provide realistic customer service training.

The application allows users to practice customer interactions, analyze customer sentiment, receive AI-powered coaching suggestions, identify escalation risks, and review previous training sessions.

The project uses a **Streamlit frontend** and a **FastAPI backend**, with Groq-powered language model integration and ChromaDB for knowledge-base retrieval.

## ✨ Key Features

- **Simulator Mode:** Practice customer support conversations with simulated customers using different personas and scenarios.
- **Manual Mode:** Interact with the system by submitting customer messages and trainee responses.
- **Replay Mode:** Review previously saved training sessions and analyze conversation history.
- **Customer Simulation Agent:** Simulates customer interactions based on selected personas and scenarios.
- **Intent and Sentiment Analysis Agent:** Identifies customer intent, sentiment, and emotional state.
- **Knowledge Recommendation Agent:** Retrieves relevant information from uploaded company documents.
- **Coaching and Response Suggestion Agent:** Provides recommended responses and coaching guidance for support representatives.
- **Escalation Risk Monitor Agent:** Identifies potential escalation risks during customer interactions.
- **Post-Interaction Summary Agent:** Generates session summaries and performance insights.
- **Knowledge Base:** Upload company policy and FAQ PDF documents for text extraction, chunking, embedding generation, and semantic retrieval.
- **Source References:** Display relevant document information to support knowledge-based responses.
- **Session Persistence:** Store and retrieve training sessions using SQLite.
- **Performance Analytics:** Review training performance and session-level insights.
- **Report Generation:** Export session reports in supported formats, including JSON, TXT, and PDF.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | Python, FastAPI |
| API Server | Uvicorn |
| AI Language Model | Groq API |
| Agent Workflow | LangGraph |
| PDF Processing | PyPDF |
| Text Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| Session Storage | SQLite |
| Data Processing | Pandas |
| Environment Configuration | Python dotenv |
| Report Generation | ReportLab |

## 📁 Project Structure

```text
ai-customer-support-coaching-assistant-development/
│
├── backend/
│   ├── main.py
│   ├── summary_agent.py
│   ├── session_store.py
│   ├── knowledge_base.py
│   ├── customer_simulator.py
│   ├── intent_agent.py
│   ├── knowledge_agent.py
│   ├── coaching_agent.py
│   ├── escalation_agent.py
│   ├── graph.py
│   └── state.py
│
├── frontend/
│   └── streamlit_app.py
│
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

*Note: Local databases, generated files, and additional project files may also be present depending on the development environment.*

## ⚙️ Prerequisites

Before running the application, ensure you have:

- Python 3.13 or a compatible Python version.
- pip package installer.
- A Groq API key for LLM-powered functionality.
- Git (optional, for repository management).

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/kulwinder9115/ai-customer-support-coach.git
cd ai-customer-support-coach
```

If you already have the project downloaded, open the project folder in VS Code.

### 2. Create a Virtual Environment

From the project root directory, run:

**Windows PowerShell:**

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

Install the required Python packages:

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder with your actual API key.

**Security Note:** Never commit your actual API key or `.env` file to GitHub or share it publicly.

### 5. Start the Backend

From the project root directory, run:

```powershell
python -m uvicorn backend.main:app --reload
```

The FastAPI backend will be available at:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

Keep this terminal running while using the application.

### 6. Start the Frontend

Open a second terminal in VS Code.

Make sure you are in the project root directory and run:

```powershell
python -m streamlit run frontend/streamlit_app.py
```

The Streamlit application will open in your browser. If it does not open automatically, use the local URL displayed in the terminal.

## 🔄 Application Workflow

1. The user opens the Streamlit application.
2. The user selects a training mode: Simulator, Manual, or Replay.
3. In Simulator Mode, a customer persona and scenario are selected to initiate a simulated interaction.
4. In Manual Mode, customer messages and trainee responses are submitted for analysis and coaching.
5. The backend processes interactions through the appropriate AI agents.
6. The Intent and Sentiment Analysis Agent evaluates customer intent and sentiment.
7. The Knowledge Recommendation Agent retrieves relevant information from the knowledge base.
8. The Coaching Agent provides response suggestions and improvement guidance.
9. The Escalation Risk Monitor identifies potential escalation risks.
10. Session information and conversation history are stored for later review.
11. The Post-Interaction Summary Agent generates session summaries and performance insights.

## 📚 Knowledge Base and RAG

The knowledge base enables the application to retrieve relevant information from company-specific documents.

The workflow includes:

1. Uploading company policy or FAQ PDF documents.
2. Extracting text from uploaded PDF files.
3. Splitting extracted text into smaller knowledge chunks.
4. Generating embeddings using Sentence Transformers.
5. Storing document chunks and embeddings in ChromaDB.
6. Retrieving relevant passages based on user queries.
7. Providing retrieved information as context for AI-generated responses.
8. Displaying relevant source information where supported.

This Retrieval-Augmented Generation (RAG) approach helps provide responses grounded in uploaded company documentation rather than relying only on general language model knowledge.

## 📊 Analytics and Reporting

The application provides post-interaction analysis and session-level performance insights.

Available reporting capabilities include:

- Conversation summaries.
- Resolution assessment.
- Customer sentiment journey.
- Frustration trend analysis.
- Turn-by-turn interaction details.
- Coaching recommendations.
- Agent performance information.
- Session performance analytics.

Reports can be exported in supported formats such as JSON, TXT, and PDF.

## 🔐 Security and Best Practices

- Store API keys and credentials in environment variables.
- Never commit `.env` files or API credentials to version control.
- Exclude virtual environments and Python cache files from Git.
- Avoid uploading confidential company documents or real customer information to public repositories.
- Validate uploaded documents and handle unsupported files safely.
- Keep local databases and generated files backed up when making significant changes.

## 🧪 Testing

The following checks can be performed to verify the application:

- Install dependencies using `requirements.txt`.
- Start the FastAPI backend and verify the API documentation.
- Start the Streamlit frontend and verify that the interface loads.
- Test Simulator Mode with different customer personas and scenarios.
- Test Manual Mode with customer messages and trainee responses.
- Verify that Replay Mode displays previously saved sessions.
- Upload a sample policy PDF and verify document ingestion.
- Submit knowledge-base queries and check retrieved passages.
- Verify that session information is saved and can be retrieved.
- Generate and download post-interaction reports.
- Review analytics and session performance information.

## 👥 Contributors

Developed collaboratively as an AI/ML project focused on customer support training, conversational AI, multi-agent workflows, and knowledge-base retrieval.

## 📌 Project Status

**Development in progress.**

The application includes customer interaction modes, AI agent workflows, knowledge-base integration, session management, and post-interaction reporting. Further improvements and testing may be added as development progresses.
