# Adversarial Test-Driven AI Debugger (Competitive Programming & LeetCode)

> **Course Homework Synthesis: Days 0, 1, and 2**  
> *Autonomous Graph-Based AI Debugging Agent with Empirical Counter-Example Verification and Human-in-the-Loop Review*

---

## 1. Executive Summary & Core Mandate

In data structures, algorithms, and competitive programming (LeetCode, Codeforces, AtCoder), an AI assistant stating *"there is a bug in line 5, here is a fix"* is insufficient. Without a counter-example, the diagnosis is unproven speculation.

### **The Fundamental Restriction**
> **The agent CANNOT declare a fix until it generates and empirically proves a concrete test case on which the original code fails.**

To enforce this constraint, this debugger implements a multi-agent adversarial graph in [LangGraph](https://github.com/langchain-ai/langgraph):
1. **Triage & Multi-State Routing:** Classifies the bug category (`syntax`, `runtime_exception`, `logic_wrong_answer`, `complexity_edge_case`).
2. **Parallel Fan-Out Specialists:** Three specialized perspectives (`logic`, `edge_case`, `runtime_and_complexity`) analyze the code concurrently in a single superstep.
3. **State Reducers:** Concurrent specialist analyses are merged using `Annotated[list, add]` to avoid `InvalidUpdateError`.
4. **Adversarial Test Case Generation:** The agent formulates a hypothesis and generates a concrete counter-example (`stdin` + `expected_output`).
5. **Empirical Code Execution Verification:** The original code is executed in an isolated subprocess on the candidate test case.
   - If the code **passes**, the test case did **not** prove the defect. The agent logs the failure into attempt history and loops back to formulate a sharper test case.
   - If the code **fails** (Wrong Answer or Runtime Error), the bug is **proven**. The agent proceeds to synthesize a fix.
6. **Fix Verification:** The corrected code is executed on the same failing test case to prove it passes without regressions.
7. **Human-In-The-Loop Review:** Execution pauses via `interrupt(...)`. The human reviews the proof audit card (input, buggy output, expected output, corrected code) and resumes with `Command(resume="approve"|"retry")`.

---

## 2. Concepts Checklist: Days 0, 1, and 2

Every concept taught across Days 0, 1, and 2 is integrated and verified in this implementation:

| Concept | Day | Implementation in this Debugger | Location |
| :--- | :---: | :--- | :--- |
| **Explicit Graph State** | **Day 0** | TypedDict `DebuggerState` holding problem statement, original code, triage, parallel findings, candidate test, execution traces, attempt history, and report | [`Homework/debugger_engine.py`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/debugger_engine.py) |
| **Graph Definition & Compilation** | **Day 0** | `StateGraph(DebuggerState)`, nodes, edges (`START`, `END`), and compilation via `builder.compile()` | [`Homework/debugger_engine.py`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/debugger_engine.py) |
| **Graph Visualization** | **Day 0** | Multi-partite topological visualization with Matplotlib & NetworkX | [`Homework/debugger_homework.ipynb`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/debugger_homework.ipynb) |
| **Structured Outputs** | **Day 1** | Strict Pydantic models: `TriageResult`, `SpecialistAnalysis`, `TestCase`, `ProposedFix` | [`Homework/debugger_engine.py`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/debugger_engine.py) |
| **Strict Route Contracts** | **Day 1** | `Literal["syntax", "runtime_exception", "logic_wrong_answer", "complexity_edge_case"]` preventing route hallucination | [`Homework/debugger_engine.py`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/debugger_engine.py) |
| **Conditional Routing** | **Day 1** | Deterministic router `route_after_test_execution` branching based on empirical execution verification | [`Homework/debugger_engine.py`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/debugger_engine.py) |
| **Bounded Retry Loop** | **Day 1** | Loop guards with `iteration`, `max_iterations`, and history accumulation avoiding infinite loops | [`Homework/debugger_engine.py`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/debugger_engine.py) |
| **Parallel Execution (Fan-Out)** | **Day 2** | Concurrent execution of 3 specialists (`logic_specialist`, `edge_case_specialist`, `complexity_specialist`) from `triage` | [`Homework/debugger_engine.py`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/debugger_engine.py) |
| **State Reducer** | **Day 2** | `Annotated[list, add]` on `parallel_diagnoses` to merge concurrent writes cleanly | [`Homework/debugger_engine.py`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/debugger_engine.py) |
| **Fan-In Node** | **Day 2** | `synthesize` node waiting for all 3 specialists before consolidating findings | [`Homework/debugger_engine.py`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/debugger_engine.py) |
| **Streaming Progress** | **Day 2** | `graph.stream(stream_mode="updates")` delivering node-by-node execution chunks live to terminal/notebook | [`Homework/run_debugger.py`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/run_debugger.py) |
| **Human-In-The-Loop (HITL)** | **Day 2** | `interrupt(...)` pausing execution, audit inspection, and resumption via `Command(resume=...)` with `MemorySaver` | [`Homework/debugger_engine.py`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/debugger_engine.py) |
| **Code Execution Engine** | **Synthesis** | Isolated subprocess Python runner capturing stdout, stderr, execution time, and exit codes with timeouts | [`Homework/code_executor.py`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/code_executor.py) |

---

## 3. Architecture & Graph Workflow

```mermaid
graph TD
    START([START]) --> triage[1. Triage Classification]
    
    %% Parallel Fan-Out
    triage --> logic[2a. Logic Specialist]
    triage --> edge[2b. Edge-Case Specialist]
    triage --> comp[2c. Complexity Specialist]
    
    %% Parallel Fan-In with Reducer
    logic --> synthesize[3. Consolidated Hypothesis]
    edge --> synthesize
    comp --> synthesize
    
    synthesize --> test_gen[4. Counter-Example Generator]
    test_gen --> verify_bug[5. Execute Original Code on Test Case]
    
    %% Conditional Check: Core Restriction
    verify_bug -- "Original Code Passed (Bug Unproven)" --> test_gen
    verify_bug -- "Original Code FAILED (Bug Proven!)" --> fix_synth[6. Fix Synthesizer]
    
    fix_synth --> verify_fix[7. Execute Corrected Code on Test Case]
    verify_fix --> hitl[8. Human-in-the-Loop Review: interrupt]
    
    hitl -- "Command(resume='retry')" --> triage
    hitl -- "Command(resume='approve')" --> finalize[9. Final Debug Report]
    
    finalize --> END([END])

    style START fill:#e0f2fe,stroke:#0284c7,stroke-width:2px;
    style END fill:#e0f2fe,stroke:#0284c7,stroke-width:2px;
    style verify_bug fill:#fee2e2,stroke:#dc2626,stroke-width:2px;
    style verify_fix fill:#dcfce7,stroke:#16a34a,stroke-width:2px;
    style hitl fill:#fef3c7,stroke:#d97706,stroke-width:2px;
```

---

## 4. File Structure

```
Homework/
├── README.md                 # Complete documentation and concepts checklist
├── debugger_engine.py        # Core LangGraph graph with all nodes, states, and reducers
├── code_executor.py          # Isolated Python code execution runner with timeouts
├── benchmarks.py             # LeetCode / Codeforces benchmark problems and bug suites
├── llm_provider.py           # Model provider (MLflow Gateway, OpenAI API, and Simulation fallback)
├── run_debugger.py           # Interactive CLI tool with streaming and HITL resume
└── debugger_homework.ipynb   # Interactive Jupyter Notebook walkthrough
```

---

## 5. Benchmark Problems (LeetCode & Codeforces)

The debugger is verified against 4 real-world competitive programming challenges containing non-trivial bugs:

### 1. LeetCode 416 / CSES: 0/1 Knapsack
- **The Defect:** Inner capacity loop runs forward (`range(weight, capacity + 1)`), unintentionally enabling unbounded item reuse.
- **Proven Counter-Example:**
  - **Input:** `1 6\n3 4` (1 item, weight 3, value 4, capacity 6)
  - **Original Buggy Output:** `8` *(reused item twice!)*
  - **Expected Output:** `4` *(item can only be taken once)*
- **Verified Fix:** Reverse inner loop `range(capacity, weight - 1, -1)`. Corrected code output: `4`.

### 2. LeetCode 300 / Codeforces: Longest Increasing Subsequence
- **The Defect:** Greedy adjacent comparison resets when an element drops, tracking contiguous subarrays rather than arbitrary subsequences.
- **Proven Counter-Example:**
  - **Input:** `6\n10 9 2 5 3 7`
  - **Original Buggy Output:** `2` *(reset on 3)*
  - **Expected Output:** `3` *(subsequence [2, 5, 7] or [2, 3, 7])*
- **Verified Fix:** O(N^2) dynamic programming checking all prior indices `j < i`. Corrected code output: `3`.

### 3. LeetCode 33 / Codeforces: Search in Rotated Sorted Array
- **The Defect:** Binary search condition uses strict inequality `nums[left] < nums[mid]`. When `left == mid` (any 2-element range), this evaluates to `False`, corrupting search branch direction.
- **Proven Counter-Example:**
  - **Input:** `2 1\n3 1` (nums=[3, 1], target=1)
  - **Original Buggy Output:** `-1` *(target not found!)*
  - **Expected Output:** `1` *(index of target)*
- **Verified Fix:** Change to `nums[left] <= nums[mid]`. Corrected code output: `1`.

### 4. LeetCode 198: House Robber / Max Non-Adjacent Sum
- **The Defect:** Rigid DP initialization accesses `dp[1] = max(nums[0], nums[1])` unconditionally, raising an unhandled `IndexError` on arrays of length 1.
- **Proven Counter-Example:**
  - **Input:** `1\n100`
  - **Original Buggy Output:** `IndexError: list assignment index out of range`
  - **Expected Output:** `100`
- **Verified Fix:** Guard condition `if n == 1: print(nums[0])`. Corrected code output: `100`.

---

## 6. How to Run

### Option A: Run the Automated Benchmark Suite
Verify all 4 benchmarks end-to-end:
```bash
./.venv/Scripts/python.exe Homework/run_debugger.py --test-all
```

### Option B: Interactive CLI with Live Streaming & Human-in-the-Loop
Run an individual problem and experience real-time streaming and HITL:
```bash
# Run on 0/1 Knapsack
./.venv/Scripts/python.exe Homework/run_debugger.py --benchmark knapsack_01

# Run on Search in Rotated Sorted Array
./.venv/Scripts/python.exe Homework/run_debugger.py --benchmark rotated_sorted_array

# Run on custom code and problem files:
./.venv/Scripts/python.exe Homework/run_debugger.py --code-file my_code.py --problem-file my_problem.txt
```

When execution pauses at the **Human-in-the-Loop checkpoint**:
- Inspect the generated failing test case and buggy output.
- Type `approve` to accept the fix.
- Type `retry` to request a refinement or another test case.
- Type custom feedback to steer the agent!

### Option C: JupyterLab Interactive Notebook
Launch JupyterLab and open [`Homework/debugger_homework.ipynb`](file:///d:/Programming%20Playground/AI%20Agents%20Playground/ai-workshop/Homework/debugger_homework.ipynb):
```bash
jupyter lab
```
Run cells sequentially to observe:
1. Graph schema definitions.
2. Topological graph visualization via NetworkX.
3. Step-by-step streaming updates.
4. Checkpointed interrupt inspection and resumption with `Command(resume=...)`.
5. Full benchmark evaluation.
