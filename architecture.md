# Dyslexia Screening System: Architecture & Conceptual Model

This document outlines the software architecture and conceptual data model for the Dyslexia Screening System. It is designed to provide a clear, structured overview suitable for academic or project supervision review.

## 1. High-Level System Architecture

The system follows a modern decoupled Client-Server architecture, utilizing a React-based Single Page Application (SPA) on the frontend and a Python FastAPI backend. The backend integrates advanced Machine Learning (ML) for risk prediction and Large Language Models (LLM) for personalized intervention generation.

```mermaid
graph TD
    %% Frontend Components
    subgraph Frontend [Client - React/Vite SPA]
        UI[User Interface]
        Pages[Pages: Dashboard, Child Detail, TestSession, Results]
        State[State Management / API Client]
        
        UI --> Pages
        Pages --> State
    end

    %% Backend Components
    subgraph Backend [Server - FastAPI]
        Router[API Routers / Controllers]
        
        subgraph Services [Application Services]
            Crud[CRUD Operations]
            Agent[Intervention Agent / RAG]
        end
        
        subgraph Adaptive [Adaptive Testing Engine]
            Orchestrator[Orchestration Engine]
            Bayes[Bayesian State Tracker]
            RF[Random Forest Predictor]
            Fatigue[Response Time & Fatigue]
        end
        
        Router --> Services
        Router --> Adaptive
    end

    %% External & Data Stores
    subgraph Data [Data & AI Stores]
        DB[(SQLite \n Relational Database)]
        Models[[Pre-trained RF Models \n .joblib]]
        VectorDB[(FAISS \n Vector Store)]
        PDFs[[Clinical Guidelines \n PDFs / JSON]]
    end
    
    subgraph External [External AI Services]
        Gemini[Google Gemini API \n LLM & Embeddings]
    end

    %% Connections
    State <-->|REST API / JSON| Router
    Crud <--> DB
    Adaptive <--> Models
    Agent <--> VectorDB
    Agent <--> PDFs
    Agent <--> Gemini
    Adaptive <--> Crud
```

### Architectural Components

*   **Frontend (React + Vite):** Handles the user interactions, consisting of a Dashboard, Child Management views, and the interactive `TestSession` page where the assessment is conducted.
*   **Backend (FastAPI):** Exposes RESTful endpoints for the frontend. It efficiently manages concurrent requests and orchestrates the core logic.
*   **Adaptive Testing Engine:** The crown jewel of the system. It uses Bayesian logic to update the child's assessed capability dynamically after each response. Features response-time penalty calculation (`rt_fatigue.py`) and utilizes a Machine Learning `Random Forest` model to classify the dyslexia risk based on the extracted features.
*   **Intervention Agent (RAG System):** Uses Langchain and Google's Gemini models. It builds a FAISS vector store from clinical PDFs. Upon completing a test, it generates a personalized, empathetic intervention plan using Retrieval-Augmented Generation based on the child's specific Dyslexia subtype and cognitive drivers.
*   **Database:** SQLite managed via SQLAlchemy ORM, holding the relational data (Children, Tests, Item Logs).

---

## 2. Conceptual Data Model (ERD)

The Entity-Relationship Diagram outlines the core business objects tracked by the system.

```mermaid
erDiagram
    CHILD {
        int id PK
        string name
        int age
        string gender
        string grade
        datetime created_at
    }
    
    TEST {
        int id PK
        int child_id FK
        string status "in_progress | completed"
        datetime start_time
        datetime end_time
        int total_time_s
        string final_risk_label
        float final_risk_score
    }
    
    ITEM {
        string id PK
        string module
        float difficulty
        int max_time_s
        string prompt_text
        string correct_option
    }
    
    TEST_ITEM_LOG {
        int test_id FK
        string item_id FK
        boolean is_correct
        float response_time_s
        datetime started_at
        datetime submitted_at
    }
    
    TEST_XAI {
        int test_id PK, FK
        text payload_json "SHAP values, feature importance"
    }

    CHILD ||--o{ TEST : "takes"
    TEST ||--o{ TEST_ITEM_LOG : "records"
    ITEM ||--o{ TEST_ITEM_LOG : "administered as"
    TEST ||--o| TEST_XAI : "generates explanation"
```

### Key Entities
1.  **Child:** The core subject taking the assessment.
2.  **Test:** Represents a single assessment session. Tracks the overall status, total duration, and the resulting risk scores.
3.  **Item:** A specific question from the question bank (e.g., Phonological Awareness, Rapid Automatized Naming). Contains difficulty parameters utilized by the Bayesian models.
4.  **Test_Item_Log:** Records the granular response metrics: whether the answer was correct, and exactly how many seconds it took to respond. This is critical for assessing processing speed or cognitive fatigue.
5.  **Test_XAI:** Stores Explainable AI (XAI) outputs, such as feature importance and SHAP values, allowing clinicians to see *why* a specific risk level was identified.

---

## 3. Core Interaction Flow: Adaptive Testing Execution

To demonstrate the dynamic capability of the backend, the following sequence diagram illustrates what happens when a child submits an answer during a test.

```mermaid
sequenceDiagram
    participant Client as React Frontend
    participant API as FastAPI Router
    participant Engine as Orchestration Engine
    participant Bayes as Bayesian Module
    participant Predictor as RF Model
    participant DB as SQLite DB

    Client->>API: POST /{test_id}/responses (item_id, is_correct, rt_seconds)
    activate API
    
    API->>Engine: process_response()
    activate Engine
    
    Engine->>Bayes: Update Trait Estimation (Theta) based on is_correct & RT
    Bayes-->>Engine: New State
    
    Engine->>Engine: Calculate extracted session features (accuracy, fatigue drift)
    
    Engine->>Predictor: predict_risk(session_features)
    activate Predictor
    Predictor-->>Engine: Risk Score & Subtype
    deactivate Predictor
    
    Engine->>Engine: Check Stopping Criteria (High Confidence OR Max Items)
    
    alt Should Stop
        Engine-->>API: result(should_stop=True, final_risk)
        API->>DB: Save Test completed + Save XAI + Trigger Intervention Agent
        API-->>Client: 200 OK {status: "completed", risk: {...}}
    else Continue Test
        Engine->>Engine: Select Next Best Item (Maximum Information)
        Engine-->>API: result(should_stop=False, next_item)
        API->>DB: Log Response
        API-->>Client: 200 OK {status: "in_progress", next_item: {...}}
    end
    
    deactivate Engine
    deactivate API
```

This dynamic updating ensures the test adapts to the child's ability, taking fewer steps to arrive at a highly confident diagnosis compared to standard static testing.
