# Dokumentasi Lengkap LangChain & LangGraph Ecosystem

**Versi Terinstall di Project: LangChain 1.2.0 | LangGraph 1.0.5**
**Tanggal Dokumentasi: 25 Desember 2025**
**Sumber: Dokumentasi Resmi python.langchain.com & docs.langchain.com**

---

## 📦 Daftar Package dalam LangChain Ecosystem

### 1. **langchain** (Main Package)

**Install:** `pip install langchain`
**Fungsi:** Package utama yang berisi semua implementasi untuk membangun aplikasi LLM.

### 2. **langchain-core**

**Fungsi:** Core interfaces dan abstractions yang digunakan di seluruh ecosystem LangChain.
**Berisi:**

- Caches
- Callbacks
- Documents
- Embeddings
- Exceptions
- Language models
- Serialization
- Output parsers
- Prompts
- Rate limiters
- Retrievers
- Runnables
- Utilities
- Vector stores

### 3. **langchain-text-splitters**

**Fungsi:** Utilities untuk memecah dokumen menjadi chunks untuk processing.

### 4. **langchain-mcp-adapters**

**Fungsi:** Membuat MCP (Model Context Protocol) tools tersedia di LangChain dan LangGraph.

### 5. **langchain-tests**

**Fungsi:** Standard test suite untuk validasi implementasi integration package.

### 6. **langchain-classic**

**Fungsi:** Legacy implementations dan components dari versi lama.

### 7. **langgraph**

**Install:** `pip install langgraph`
**Fungsi:** Framework untuk membangun stateful AI agents dengan graph-based workflow.

### 8. **langgraph-checkpoint**

**Fungsi:** Checkpointing untuk persistence dan recovery agent state.

### 9. **langgraph-prebuilt**

**Fungsi:** Pre-built agents dan components (termasuk LangMem untuk memory).

---

## 🔧 LANGCHAIN CORE MODULES

### 📄 Documents (`langchain_core.documents`)

| Class/Function | Deskripsi                           | Use Case                            |
| -------------- | ----------------------------------- | ----------------------------------- |
| `Document`     | Struktur data standar untuk dokumen | Menyimpan teks + metadata untuk RAG |
| `page_content` | Atribut untuk konten teks           | Teks yang akan di-embed             |
| `metadata`     | Atribut untuk metadata              | Info tambahan (title, source, dll)  |

**Contoh:**

```python
from langchain_core.documents import Document

doc = Document(
    page_content="Ini adalah konten dokumen...",
    metadata={
        "title": "Judul Dokumen",
        "source": "file.pdf",
        "page": 1
    }
)
```

---

### 💬 Messages (`langchain_core.messages`)

| Class           | Deskripsi                       | Kapan Digunakan             |
| --------------- | ------------------------------- | --------------------------- |
| `BaseMessage`   | Base class untuk semua messages | Abstraksi dasar             |
| `HumanMessage`  | Pesan dari user                 | Input user ke agent         |
| `AIMessage`     | Response dari AI/LLM            | Output dari model           |
| `ToolMessage`   | Hasil eksekusi tool             | Response dari tool ke agent |
| `SystemMessage` | Instruksi sistem                | Prompt persona/behavior     |

**Contoh:**

```python
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

messages = [
    SystemMessage(content="Kamu adalah asisten yang membantu."),
    HumanMessage(content="Apa itu Python?"),
    AIMessage(content="Python adalah bahasa pemrograman..."),
]
```

---

### 📝 Prompts (`langchain_core.prompts`)

| Class                 | Deskripsi                    | Use Case                  |
| --------------------- | ---------------------------- | ------------------------- |
| `PromptTemplate`      | Template dengan variabel     | Simple text prompts       |
| `ChatPromptTemplate`  | Template untuk chat messages | Multi-turn conversations  |
| `MessagesPlaceholder` | Placeholder untuk messages   | Dynamic message insertion |

**Contoh:**

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Kamu adalah asisten {role}."),
    ("human", "{question}")
])

formatted = prompt.format_messages(role="helpful", question="Apa kabar?")
```

---

### 🔄 Runnables (`langchain_core.runnables`)

| Class/Method          | Deskripsi                         | Use Case              |
| --------------------- | --------------------------------- | --------------------- |
| `Runnable`            | Base interface untuk semua chains | Composable components |
| `RunnableLambda`      | Wrapper untuk fungsi Python       | Custom processing     |
| `RunnablePassthrough` | Pass input tanpa modifikasi       | Chain building        |
| `RunnableParallel`    | Jalankan runnables secara paralel | Concurrent processing |
| `RunnableSequence`    | Chain runnables berurutan         | Pipeline building     |
| `invoke()`            | Jalankan dengan single input      | Normal execution      |
| `batch()`             | Jalankan dengan multiple inputs   | Batch processing      |
| `stream()`            | Stream output                     | Real-time response    |

**Chain dengan Pipe Operator:**

```python
chain = prompt | model | output_parser
result = chain.invoke({"question": "..."})
```

---

### 📊 Output Parsers (`langchain_core.output_parsers`)

| Class                  | Deskripsi                   | Use Case           |
| ---------------------- | --------------------------- | ------------------ |
| `StrOutputParser`      | Parse output sebagai string | Simple text output |
| `JsonOutputParser`     | Parse output sebagai JSON   | Structured data    |
| `PydanticOutputParser` | Parse ke Pydantic model     | Type-safe parsing  |

---

### 📁 Embeddings (`langchain_core.embeddings`)

| Class        | Deskripsi                         |
| ------------ | --------------------------------- |
| `Embeddings` | Base class untuk embedding models |

---

### 🗃️ Vector Stores (`langchain_core.vectorstores`)

| Class                            | Deskripsi                         |
| -------------------------------- | --------------------------------- |
| `VectorStore`                    | Base class untuk vector databases |
| `similarity_search()`            | Cari dokumen mirip                |
| `similarity_search_with_score()` | Cari dengan relevance score       |
| `add_documents()`                | Tambah dokumen ke store           |

---

### 🔍 Retrievers (`langchain_core.retrievers`)

| Class           | Deskripsi                   | Use Case         |
| --------------- | --------------------------- | ---------------- |
| `BaseRetriever` | Base class untuk retrievers | Custom retrieval |
| `invoke()`      | Get relevant documents      | RAG retrieval    |

---

### 📞 Callbacks (`langchain_core.callbacks`)

| Class                 | Deskripsi                | Use Case               |
| --------------------- | ------------------------ | ---------------------- |
| `CallbackHandler`     | Handler untuk events     | Logging, monitoring    |
| `BaseCallbackManager` | Manage multiple handlers | Callback orchestration |

---

## 🤖 LANGCHAIN MAIN MODULES

### 🧠 Chat Models (`langchain.chat_models`)

| Function/Class      | Deskripsi                       | Use Case             |
| ------------------- | ------------------------------- | -------------------- |
| `init_chat_model()` | Initialize chat model by string | Universal model init |

**Contoh:**

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("gpt-4o")  # atau "anthropic:claude-3", "google:gemini-pro"
```

---

### 🛠️ Tools (`langchain.tools`)

| Decorator/Class | Deskripsi                    | Use Case                   |
| --------------- | ---------------------------- | -------------------------- |
| `@tool`         | Decorator untuk membuat tool | Define custom tools        |
| `Tool`          | Class untuk tool             | Programmatic tool creation |

**Contoh Basic Tool:**

```python
from langchain.tools import tool

@tool
def search_database(query: str, limit: int = 10) -> str:
    """Search the customer database for records matching the query.

    Args:
        query: Search terms to look for
        limit: Maximum number of results to return
    """
    return f"Found {limit} results for '{query}'"
```

**Custom Tool Name & Description:**

```python
@tool("web_search", description="Search the web for information.")
def search(query: str) -> str:
    """Search the web."""
    return f"Results for: {query}"
```

**Advanced Schema dengan Pydantic:**

```python
from pydantic import BaseModel, Field
from typing import Literal

class WeatherInput(BaseModel):
    """Input for weather queries."""
    location: str = Field(description="City name or coordinates")
    units: Literal["celsius", "fahrenheit"] = Field(default="celsius")

@tool(args_schema=WeatherInput)
def get_weather(location: str, units: str = "celsius") -> str:
    """Get current weather."""
    return f"Weather in {location}: 22°{units[0].upper()}"
```

---

### 🤖 Agents (`langchain.agents`)

| Function         | Deskripsi                         | Use Case            |
| ---------------- | --------------------------------- | ------------------- |
| `create_agent()` | Buat agent dengan model dan tools | Main agent creation |

**Contoh:**

```python
from langchain.agents import create_agent

agent = create_agent(
    model="gpt-4o",
    tools=[search_tool, weather_tool],
    system_prompt="You are a helpful assistant."
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "What's the weather?"}]
})
```

**Agent dengan Middleware:**

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

agent = create_agent(
    model="gpt-4o",
    tools=[...],
    middleware=[
        SummarizationMiddleware(model="gpt-4o-mini", trigger=("tokens", 4000))
    ]
)
```

---

## 🔌 MIDDLEWARE SYSTEM

### Provider-Agnostic Middleware

| Middleware                  | Fungsi                                              | Use Case               |
| --------------------------- | --------------------------------------------------- | ---------------------- |
| `SummarizationMiddleware`   | Ringkas conversation yang panjang                   | Long conversations     |
| `HumanInTheLoopMiddleware`  | Approval manusia sebelum aksi                       | Sensitive operations   |
| `ModelCallLimitMiddleware`  | Batasi jumlah API calls                             | Cost control           |
| `ToolCallLimitMiddleware`   | Batasi jumlah tool calls                            | Prevent runaway        |
| `ModelFallbackMiddleware`   | Fallback ke model lain jika error                   | Reliability            |
| `PIIMiddleware`             | Deteksi dan redact PII                              | Privacy/compliance     |
| `ToolRetryMiddleware`       | Retry tool yang gagal                               | Error handling         |
| `ModelRetryMiddleware`      | Retry model yang gagal                              | Error handling         |
| `LLMToolSelectorMiddleware` | LLM pilih tools yang relevan                        | Dynamic tool selection |
| `LLMToolEmulatorMiddleware` | Emulasi tool calling untuk model yang tidak support | Compatibility          |
| `ContextEditingMiddleware`  | Edit context sebelum model call                     | Context manipulation   |
| `ShellToolMiddleware`       | Eksekusi shell commands                             | System access          |
| `FileSearchMiddleware`      | Search files                                        | File operations        |

---

### SummarizationMiddleware

**Fungsi:** Otomatis meringkas conversation history yang terlalu panjang.

```python
from langchain.agents.middleware import SummarizationMiddleware

SummarizationMiddleware(
    model="gpt-4o-mini",           # Model untuk summarization
    trigger=("tokens", 4000),       # Kapan trigger: tokens/messages/fraction
    keep=("messages", 20),          # Berapa yang dipertahankan
)
```

---

### PIIMiddleware

**Fungsi:** Deteksi dan handle Personally Identifiable Information.

```python
from langchain.agents.middleware import PIIMiddleware

PIIMiddleware(
    "email",                    # Tipe PII: email, credit_card, ssn, phone
    strategy="redact",          # Strategy: redact, mask, hash, block
    apply_to_input=True         # Apply ke input user
)

# Custom PII detector
PIIMiddleware(
    "api_key",
    detector=r"sk-[a-zA-Z0-9]{32}",  # Regex pattern
    strategy="block"
)
```

---

### ModelCallLimitMiddleware

**Fungsi:** Batasi jumlah API calls untuk cost control.

```python
from langchain.agents.middleware import ModelCallLimitMiddleware

ModelCallLimitMiddleware(
    thread_limit=10,        # Max calls per thread
    run_limit=5,            # Max calls per run
    exit_behavior="end"     # "end" atau "error"
)
```

---

### Custom Middleware Decorators

| Decorator         | Kapan Dipanggil               |
| ----------------- | ----------------------------- |
| `@before_model`   | Sebelum setiap model call     |
| `@after_model`    | Setelah setiap model response |
| `@wrap_tool_call` | Wrap tool execution           |

---

## 📊 MODEL METHODS

### Key Methods

| Method           | Deskripsi               | Return Type        |
| ---------------- | ----------------------- | ------------------ |
| `invoke(input)`  | Single synchronous call | Message            |
| `stream(input)`  | Stream response         | Iterator           |
| `batch(inputs)`  | Process multiple inputs | List[Message]      |
| `ainvoke(input)` | Async invoke            | Awaitable[Message] |
| `astream(input)` | Async stream            | AsyncIterator      |

---

### Tool Calling

```python
from langchain.tools import tool

@tool
def get_weather(location: str) -> str:
    """Get the weather at a location."""
    return f"It's sunny in {location}."

# Bind tools to model
model_with_tools = model.bind_tools([get_weather])

# Model generates tool calls
response = model_with_tools.invoke("What's the weather in Boston?")

# Access tool calls
for tool_call in response.tool_calls:
    print(f"Tool: {tool_call['name']}")
    print(f"Args: {tool_call['args']}")
```

**Force Tool Call:**

```python
model_with_tools = model.bind_tools([tool], tool_choice="any")
```

---

### Structured Output

**Dengan Pydantic:**

```python
from pydantic import BaseModel, Field

class Movie(BaseModel):
    title: str = Field(description="Movie title")
    year: int = Field(description="Release year")
    rating: float = Field(description="Rating out of 10")

model_with_structure = model.with_structured_output(Movie)
response = model_with_structure.invoke("Details about Inception")
# response adalah Movie object
```

**Dengan TypedDict:**

```python
from typing_extensions import TypedDict, Annotated

class MovieDict(TypedDict):
    title: Annotated[str, ..., "Movie title"]
    year: Annotated[int, ..., "Release year"]

model.with_structured_output(MovieDict)
```

---

## 🔀 LANGGRAPH

### Core Components

| Component       | Deskripsi                          |
| --------------- | ---------------------------------- |
| `StateGraph`    | Graph dengan typed state           |
| `MessagesState` | Pre-built state untuk messages     |
| `START`         | Entry point constant               |
| `END`           | Exit point constant                |
| `add_messages`  | Reducer untuk message accumulation |

---

### StateGraph

```python
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict

class MyState(TypedDict):
    messages: list
    counter: int

# Create graph
graph = StateGraph(MyState)

# Add nodes
graph.add_node("my_node", my_function)

# Add edges
graph.add_edge(START, "my_node")
graph.add_edge("my_node", END)

# Compile
compiled = graph.compile()

# Run
result = compiled.invoke({"messages": [], "counter": 0})
```

---

### MessagesState

```python
from langgraph.graph import MessagesState, StateGraph

class MyState(MessagesState):
    # Inherits 'messages' with add_messages reducer
    extra_field: int

graph = StateGraph(MyState)
```

---

### Reducers

**Fungsi:** Mengontrol bagaimana state updates di-merge.

```python
from typing_extensions import Annotated
from langgraph.graph.message import add_messages

class State(TypedDict):
    # add_messages akan APPEND messages, bukan replace
    messages: Annotated[list, add_messages]
    # Tanpa reducer, value akan di-REPLACE
    counter: int
```

---

### Conditional Branching

```python
def should_continue(state):
    if condition:
        return "node_a"
    else:
        return "node_b"

graph.add_conditional_edges(
    "source_node",
    should_continue,
    {"node_a": "node_a", "node_b": "node_b"}
)
```

---

### Graph Features

| Feature               | Deskripsi                     |
| --------------------- | ----------------------------- |
| Parallel Nodes        | Jalankan nodes secara paralel |
| Conditional Branching | Routing berdasarkan kondisi   |
| Loops                 | Iterative processing          |
| Map-Reduce            | Fan-out dan aggregate         |
| Async Support         | Native async/await            |
| Retry Policies        | Automatic retry on failure    |
| Node Caching          | Cache node results            |

---

### Durable Execution & Checkpointing

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver

# In-memory (development)
checkpointer = InMemorySaver()

# PostgreSQL (production)
checkpointer = PostgresSaver.from_conn_string("postgresql://...")

# Compile with checkpointer
graph = graph_builder.compile(checkpointer=checkpointer)

# Resume from checkpoint
config = {"configurable": {"thread_id": "user_123"}}
result = graph.invoke(state, config=config)
```

---

### Human-in-the-Loop

```python
from langgraph.types import interrupt, Command

def sensitive_node(state):
    # Pause for human approval
    approval = interrupt("Approve this action?")

    if approval["approved"]:
        # Continue
        return {"action": "approved"}
    else:
        return Command(goto=END)
```

---

### Command API

```python
from langgraph.types import Command

def my_node(state):
    # Update state AND navigate
    return Command(
        update={"messages": [AIMessage("Hello")]},
        goto="next_node"
    )
```

---

## 🔗 INTEGRATION PACKAGES

### LLM Providers

| Package                  | Provider                |
| ------------------------ | ----------------------- |
| `langchain-openai`       | OpenAI (GPT-4, GPT-3.5) |
| `langchain-anthropic`    | Anthropic (Claude)      |
| `langchain-google-genai` | Google (Gemini)         |
| `langchain-mistralai`    | Mistral AI              |
| `langchain-cohere`       | Cohere                  |
| `langchain-fireworks`    | Fireworks AI            |
| `langchain-groq`         | Groq                    |
| `langchain-together`     | Together AI             |

### Vector Stores

| Package              | Database              |
| -------------------- | --------------------- |
| `langchain-pinecone` | Pinecone              |
| `langchain-chroma`   | Chroma                |
| `langchain-weaviate` | Weaviate              |
| `langchain-qdrant`   | Qdrant                |
| `langchain-milvus`   | Milvus                |
| `langchain-postgres` | PostgreSQL + pgvector |

### Other Integrations

| Package                   | Service                |
| ------------------------- | ---------------------- |
| `langchain-community`     | Community integrations |
| `langchain-mongodb`       | MongoDB                |
| `langchain-elasticsearch` | Elasticsearch          |

---

## 📊 langchain-openai Package

### ChatOpenAI

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0.7,
    max_tokens=1000,
    openai_api_key="..."
)
```

### OpenAIEmbeddings

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key="..."
)

# Embed single text
vector = embeddings.embed_query("Hello world")

# Embed multiple texts
vectors = embeddings.embed_documents(["Hello", "World"])
```

---

## 📊 langchain-pinecone Package

### PineconeVectorStore

```python
from langchain_pinecone import PineconeVectorStore

vector_store = PineconeVectorStore(
    index=pinecone_index,
    embedding=embeddings,
    namespace="my-namespace"
)

# Add documents
vector_store.add_documents(documents, ids=["id1", "id2"])

# Search
results = vector_store.similarity_search(query, k=5)

# Search with scores
results = vector_store.similarity_search_with_score(query, k=5)
```

---

## 🔄 Perbandingan Components

### StateGraph vs create_agent

| Aspek      | StateGraph (LangGraph) | create_agent (LangChain) |
| ---------- | ---------------------- | ------------------------ |
| Level      | Low-level              | High-level               |
| Control    | Full control           | Abstracted               |
| Complexity | More complex           | Simpler                  |
| Middleware | Manual                 | Built-in support         |
| Use Case   | Custom workflows       | Standard agents          |

### @tool vs Tool class

| Aspek    | @tool Decorator           | Tool Class            |
| -------- | ------------------------- | --------------------- |
| Syntax   | Simpler                   | More verbose          |
| Schema   | From docstring/type hints | Manual definition     |
| Use Case | Most cases                | Complex customization |

### invoke vs stream

| Aspek    | invoke()                    | stream()                   |
| -------- | --------------------------- | -------------------------- |
| Return   | Complete response           | Chunks                     |
| Latency  | Higher (waits for complete) | Lower (starts immediately) |
| Use Case | Batch processing            | Real-time UI               |

---

## 📚 Referensi

| Resource       | URL                                                      |
| -------------- | -------------------------------------------------------- |
| LangChain Docs | https://docs.langchain.com                               |
| API Reference  | https://python.langchain.com/api_reference/              |
| LangGraph Docs | https://docs.langchain.com/oss/python/langgraph/overview |
| GitHub         | https://github.com/langchain-ai/langchain                |

---

_Dokumentasi ini dibuat berdasarkan LangChain 1.2.0 dan LangGraph 1.0.5_
_Sumber: Dokumentasi resmi LangChain per 25 Desember 2025_
