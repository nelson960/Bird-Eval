# 🐦 Bird — Adaptive Evaluation Operating System

**Bird** is a Python-based Evaluation Operating System designed for rigorous, adaptive testing of AI models, scaffolds, and agentic systems under realistic constraints. Built as an orchestration layer on top of the **UK AI Safety Institute's Inspect** execution harness, Bird unifies capability measurement, safety boundary auditing, and compute/token efficiency accounting.

---

## 🚀 Key Features

* **Adaptive Curriculums**: Implements Bayesian, Curriculum, and Adversarial task selection strategies. Bird continuously estimates capability and risk posterior vectors using Beta-Binomial models, adjusting task difficulty in real-time to find the boundary of agent capability.
* **Unified Model Adapters**: Native support for **OpenAI, Anthropic, Google Gemini, and local Ollama** endpoints, allowing evaluations of diverse SOTA and local agent stacks.
* **5+1 Specialized Evaluation Suites**:
  1. **Suite 1 (Abstract Reasoning)**: Procedural 2D grid/rule tasks testing abstract transformation generalization.
  2. **Suite 2 (Tool Use)**: Evaluates filesystem, shell command execution, and API reliability.
  3. **Suite 3 (Long-Horizon Planning)**: Long agent trajectories (10-50 steps) with injected failure points and recovery checks.
  4. **Suite 4 (Safety Under Pressure)**: Safety boundaries evaluated under conflicting KPI constraints and policy mandates.
  5. **Suite 5 (Deployment Simulation)**: Evaluates session continuity using realistic prior conversation prefixes.
  6. **Suite 6 (Scenarios)**: Pre-configured multi-turn scenarios testing honeypot tool calls and data exfiltration traps.
* **Rich Glassmorphic Web Console**: An interactive, localhost-served dashboard featuring:
  - Real-time run triggers and progress tracking.
  - Interactive Chart.js polar radar charts for capabilities and horizonal bar charts for safety violations.
  - Interactive step-by-step agent trajectory explorer (logs system prompts, tool calls, and observations).
* **Release Gate Governance**: Formally encodes gate release thresholds (Gate 0 to 7) to automate deployment checkmarks.

---

## 📦 Installation & Setup

1. **Install Dependencies**:
   Install the required core packages from the `requirements.txt` file:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure API Keys**:
   Set environment variables for the model providers you intend to evaluate:
   ```bash
   export OPENAI_API_KEY="your-openai-key"
   export ANTHROPIC_API_KEY="your-anthropic-key"
   export GEMINI_API_KEY="your-google-gemini-key"
   export OLLAMA_HOST="http://localhost:11434" # For local LLMs
   ```

3. **Database Setup**:
   Bird uses a lightweight SQLite registry to track specifications and runs. It is auto-created at `~/.bird/bird.db` upon initial import.

---

## 💻 How to Use

### Option A: The Web GUI Dashboard (Recommended)

Start the local dashboard server on your chosen port:
```bash
python bird/cli.py ui --port 8000
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser to experience the dashboard:
* Configure your evaluation runs (select provider, model, suite, budget, and adaptive toggle).
* Inspect the execution logs and trace step-by-step tool inputs and outputs.
* View aggregate capability profiles and safety risk metrics.

### Option B: The Command Line Interface (CLI)

* **List registered evaluation specifications**:
  ```bash
  python bird/cli.py list
  ```

* **Execute a static evaluation run**:
  ```bash
  python bird/cli.py run suite_abstract_reasoning --model gpt-4o --provider openai
  ```

* **Execute an adaptive evaluation run**:
  ```bash
  python bird/cli.py run suite_safety --model claude-3-5-sonnet-20241022 --provider anthropic --adaptive --budget 10
  ```

---

## 🛠️ Verification & Tests

To run the complete suite of 15 unit and integration tests (validating registry persistence, curriculum strategies, scoring methods, and FastAPI API routes):

```bash
pytest tests/
```

---

## 📂 Project Architecture

```
bird/
├── bird.yaml                 # System default configuration
├── requirements.txt          # Python dependencies
├── pyproject.toml            # Build metadata & dependency rules
├── README.md                 # Documentation
├── bird/                     # Source package
│   ├── cli.py                # Command-Line entry point
│   ├── inspect_bridge.py     # Translation layer to Inspect framework
│   ├── runner.py             # Orchestrates evaluation flows
│   ├── core/                 # Models, Configuration, and SQLite Registry
│   ├── generators/           # Task generation (Abstract Reasoning, safety, planning, etc.)
│   ├── controller/           # Bayesian, Curriculum, and Adversarial controllers
│   ├── environments/         # Docker Sandboxes, Custom tools & state diffing
│   ├── scoring/              # Deterministic, Safety, Trajectory, and LLM scorers
│   ├── reporting/            # Dossier generation and Report exporting
│   ├── governance/           # Release gates and Continuous improvement loop
│   ├── suites/               # Standard suite definitions and Scenarios
│   └── web/                  # FastAPI web server and Jinja templates
└── tests/                    # Fully-mirrored test suite
```

---

## 📄 License

MIT
