"""Core Adversarial Test-Driven Debugger Graph.

Incorporates all concepts from Day 0, Day 1, and Day 2:
- Day 0: StateGraph, explicit TypedDict state, compiled graph execution, state reading
- Day 1: Structured outputs (Pydantic, Literal), triage multi-state routing, bounded loops, attempt history
- Day 2: Parallel fan-out/fan-in with reducers (`Annotated[list, add]`), streaming progress, human-in-the-loop (`interrupt`, `Command`)
- User Requirement: STRICT RESTRICTION that a fix CANNOT be accepted until a concrete test case
  is generated and verified to fail on the original code!
"""

from __future__ import annotations

import sys
from operator import add
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from code_executor import execute_code, compare_outputs, normalize_output
from llm_provider import get_llm


# ==============================================================================
# 1. STRUCTURED OUTPUT SCHEMAS (Day 1 Concept)
# ==============================================================================

class TriageResult(BaseModel):
    """Categorization and initial triage of the bug."""
    category: Literal["syntax", "runtime_exception", "logic_wrong_answer", "complexity_edge_case"] = Field(
        description="The primary bug classification"
    )
    summary: str = Field(description="High-level 1-sentence summary of the bug mechanism")
    suspected_line_or_block: str = Field(description="Exact code fragment or loop suspected")


class SpecialistAnalysis(BaseModel):
    """Deep analysis from an individual specialist."""
    category: str = Field(description="Specialist specialty: logic, edge_case, or runtime_and_complexity")
    analysis: str = Field(description="Detailed diagnostic findings from this perspective")
    edge_case_risk: str = Field(description="Specific inputs or constraints likely to trigger this failure")


class TestCase(BaseModel):
    """Counter-example test case specifically designed to fail on the original code."""
    stdin: str = Field(description="Exact input string matching problem stdin specification")
    expected_output: str = Field(description="Exact expected stdout that a correct solution must produce")
    explanation: str = Field(description="Why this test case is valid and why the buggy code will fail it")
    failure_mechanism: str = Field(description="Expected failure behavior (e.g. wrong answer value, TLE, crash)")


class ProposedFix(BaseModel):
    """Proposed minimal fix for the diagnosed issue."""
    explanation: str = Field(description="Root cause explanation and why the proposed fix works")
    changes_made: str = Field(description="Exact summary of changes applied to the code")
    corrected_code: str = Field(description="Full corrected Python code ready for execution")
    solved: bool = Field(description="True if the fix addresses all diagnosed issues")


# ==============================================================================
# 2. SHARED GRAPH STATE (Day 0 & Day 2 Reducers Concept)
# ==============================================================================

class DebuggerState(TypedDict, total=False):
    problem_statement: str
    original_code: str
    language: str
    
    # Day 1: Triage
    triage: TriageResult
    
    # Day 2: Parallel fan-out / fan-in with reducer
    parallel_diagnoses: Annotated[List[str], add]
    
    root_cause_hypothesis: str
    
    # Test generation & verification
    candidate_test: TestCase
    buggy_execution: Dict[str, Any]
    test_verified: bool  # True iff original code ACTUALLY FAILED on candidate_test
    
    # Fix synthesis & verification
    proposed_fix: ProposedFix
    fix_execution: Dict[str, Any]
    fix_verified: bool   # True iff corrected code passes candidate_test
    
    # Day 1 & 2: Bounded retry loop and history
    iteration: int
    max_iterations: int
    history: Annotated[List[Dict[str, Any]], add]
    
    # Day 2: Human-in-the-loop review
    human_feedback: str
    human_approved: bool
    status: str
    final_report: Dict[str, Any]


# ==============================================================================
# 3. NODE IMPLEMENTATIONS
# ==============================================================================

TRIAGE_PROMPT = """You are an expert Competitive Programming & Code Debugger.
Analyze the problem statement and the user's buggy code.
Classify the primary issue into exactly one of:
- syntax: Cannot be parsed or compiled.
- runtime_exception: Raises IndexError, RecursionError, ZeroDivisionError, etc. during runtime.
- logic_wrong_answer: Runs cleanly but computes an incorrect mathematical or algorithmic result.
- complexity_edge_case: Exceeds time/memory limits or fails on extreme boundaries (n=0, n=1, duplicates).
"""

SPECIALIST_PROMPT = """You are an elite {category} specialist in algorithm design and competitive programming.
Analyze the problem statement and buggy code specifically for {category} vulnerabilities.
Previous feedback / context: {context}
Provide a targeted analysis and state the exact inputs or constraints that will expose this weakness.
"""

TEST_CASE_PROMPT = """You are an Adversarial Test Case Generator for Competitive Programming.
Your sole mission is to generate a CONCRETE COUNTER-EXAMPLE where the provided code WILL FAIL.
RESTRICTION: The test case must be completely valid according to the problem constraints,
but specifically targeted to break the code.

Problem:
{problem}

Buggy Code:
{code}

Diagnosed Root Cause:
{diagnosis}

Previous failed test generation attempts (do NOT repeat these if the buggy code passed them):
{history}

Human Feedback (if any):
{feedback}

Return the exact stdin and expected output that proves this bug exists.
"""

FIX_PROMPT = """You are a Principal Software Engineer.
Given the problem, the buggy code, the root cause, and the PROVEN FAILING TEST CASE,
write the minimal, robust, and clean corrected solution.

Problem:
{problem}

Buggy Code:
{code}

Proven Failing Test Case:
Input:
{stdin}
Expected Output:
{expected}
Actual Buggy Output:
{actual}

Write the full corrected code.
"""


def triage_node(state: DebuggerState) -> Dict[str, Any]:
    """Node 1: Classify bug and identify suspicious mechanism."""
    llm = get_llm()
    structured_llm = llm.with_structured_output(TriageResult)
    
    result = structured_llm.invoke([
        {"role": "system", "content": TRIAGE_PROMPT},
        {"role": "user", "content": f"Problem:\n{state['problem_statement']}\n\nCode:\n{state['original_code']}"},
    ])
    
    return {
        "triage": result,
        "iteration": state.get("iteration", 0) + 1,
        "status": "triaged",
    }


def make_specialist_node(category: str):
    """Factory for parallel specialist nodes (Day 2 Fan-out)."""
    def specialist_node(state: DebuggerState) -> Dict[str, Any]:
        llm = get_llm()
        structured_llm = llm.with_structured_output(SpecialistAnalysis)
        
        context = state.get("human_feedback", "") or "First analysis pass"
        result = structured_llm.invoke([
            {"role": "system", "content": SPECIALIST_PROMPT.format(category=category, context=context)},
            {"role": "user", "content": f"Problem:\n{state['problem_statement']}\n\nCode:\n{state['original_code']}"},
        ])
        
        entry = f"[{category.upper()}] {result.analysis} (Risk: {result.edge_case_risk})"
        return {"parallel_diagnoses": [entry]}
    
    return specialist_node


def synthesize_node(state: DebuggerState) -> Dict[str, Any]:
    """Node 3 (Fan-in): Synthesize parallel diagnoses into a unified root-cause hypothesis."""
    diagnoses = state.get("parallel_diagnoses", [])
    merged_insights = "\n".join(diagnoses)
    triage = state.get("triage")
    triage_info = f"{triage.category}: {triage.summary}" if triage else "General logic defect"
    
    hypothesis = (
        f"Triage: {triage_info}\n"
        f"Consolidated Specialist Findings:\n{merged_insights}"
    )
    return {
        "root_cause_hypothesis": hypothesis,
        "status": "synthesized",
    }


def test_case_generator_node(state: DebuggerState) -> Dict[str, Any]:
    """Node 4: Generate a concrete counter-example test case to prove the failure."""
    llm = get_llm()
    structured_llm = llm.with_structured_output(TestCase)
    
    history_records = [
        f"Attempt {h.get('iteration')}: Stdin='{h.get('test_stdin')}' -> Buggy output='{h.get('buggy_stdout')}' (Did not fail)"
        for h in state.get("history", [])
        if not h.get("test_verified", False)
    ]
    history_str = "\n".join(history_records) if history_records else "None"
    
    test_case = structured_llm.invoke([
        {"role": "system", "content": TEST_CASE_PROMPT.format(
            problem=state["problem_statement"],
            code=state["original_code"],
            diagnosis=state.get("root_cause_hypothesis", ""),
            history=history_str,
            feedback=state.get("human_feedback", "None"),
        )},
        {"role": "user", "content": "Generate the adversarial counter-example test case."},
    ])
    
    return {
        "candidate_test": test_case,
        "status": "test_case_generated",
    }


def execution_verifier_node(state: DebuggerState) -> Dict[str, Any]:
    """Node 5: Execute original code on candidate test case to PROVE the failure.
    
    CRITICAL USER RESTRICTION: A fix cannot be claimed until we have verified that
    the original code fails on this test case!
    """
    test_case = state["candidate_test"]
    original_code = state["original_code"]
    
    exec_result = execute_code(original_code, stdin=test_case.stdin, timeout=3.0)
    
    # Did the original code fail?
    # Failure occurs if:
    # 1. Status is not OK (runtime error, timeout, syntax error)
    # 2. stdout does NOT match expected output
    is_match = compare_outputs(exec_result["stdout"], test_case.expected_output)
    code_failed = (not exec_result["success"]) or (not is_match)
    
    history_entry = {
        "iteration": state.get("iteration", 1),
        "test_stdin": test_case.stdin,
        "expected_output": test_case.expected_output,
        "buggy_stdout": exec_result["stdout"],
        "buggy_status": exec_result["status"],
        "test_verified": code_failed,
    }
    
    return {
        "buggy_execution": exec_result,
        "test_verified": code_failed,
        "history": [history_entry],
        "status": "tested_on_buggy_code",
    }


def fix_synthesizer_node(state: DebuggerState) -> Dict[str, Any]:
    """Node 6: Synthesize a corrected implementation given the proven failing test case."""
    llm = get_llm()
    structured_llm = llm.with_structured_output(ProposedFix)
    test_case = state["candidate_test"]
    buggy_exec = state.get("buggy_execution", {})
    
    fix_result = structured_llm.invoke([
        {"role": "system", "content": FIX_PROMPT.format(
            problem=state["problem_statement"],
            code=state["original_code"],
            stdin=test_case.stdin,
            expected=test_case.expected_output,
            actual=buggy_exec.get("stdout", "Error: " + buggy_exec.get("stderr", "")),
        )},
        {"role": "user", "content": "Produce the minimal corrected code."},
    ])
    
    return {
        "proposed_fix": fix_result,
        "status": "fix_synthesized",
    }


def fix_verifier_node(state: DebuggerState) -> Dict[str, Any]:
    """Node 7: Execute the corrected code on the failing test case to verify the fix."""
    fix = state["proposed_fix"]
    test_case = state["candidate_test"]
    
    fix_exec = execute_code(fix.corrected_code, stdin=test_case.stdin, timeout=3.0)
    fix_passed = fix_exec["success"] and compare_outputs(fix_exec["stdout"], test_case.expected_output)
    
    return {
        "fix_execution": fix_exec,
        "fix_verified": fix_passed,
        "status": "fix_verified" if fix_passed else "fix_failed_verification",
    }


def human_review_node(state: DebuggerState) -> Command[Literal["triage", "finalize_report"]]:
    """Node 8: Human-in-the-Loop review using interrupt() and Command() (Day 2 HITL Concept).
    
    Presents the human with:
    - Root cause
    - Proven failing test case
    - Buggy output vs Expected output
    - Corrected code
    - Verification outcome
    
    Human responds with 'approve', 'retry', or custom guidance text.
    """
    test_case = state.get("candidate_test")
    buggy_exec = state.get("buggy_execution", {})
    fix = state.get("proposed_fix")
    fix_exec = state.get("fix_execution", {})
    
    review_payload = {
        "iteration": state.get("iteration", 1),
        "root_cause": state.get("root_cause_hypothesis", ""),
        "failing_test_case": {
            "stdin": test_case.stdin if test_case else "",
            "expected_output": test_case.expected_output if test_case else "",
            "buggy_code_output": buggy_exec.get("stdout", ""),
            "buggy_code_status": buggy_exec.get("status", ""),
            "test_verified_as_failing": state.get("test_verified", False),
        },
        "proposed_fix": {
            "explanation": fix.explanation if fix else "",
            "changes_made": fix.changes_made if fix else "",
            "corrected_code": fix.corrected_code if fix else "",
            "fix_passed_failing_case": state.get("fix_verified", False),
            "fix_output": fix_exec.get("stdout", ""),
        },
        "prompt": "Enter 'approve' to accept the fix, 'retry' to reject, or type custom feedback:",
    }
    
    # Pause execution and wait for human input
    decision = interrupt(review_payload)
    
    decision_str = str(decision).strip().lower()
    
    # Bounded retry rules:
    max_iter = state.get("max_iterations", 4)
    current_iter = state.get("iteration", 1)
    
    if decision_str in ("approve", "accept", "yes", "y", "ok"):
        return Command(
            goto="finalize_report",
            update={"human_approved": True, "human_feedback": "Approved by human reviewer."}
        )
    elif current_iter >= max_iter:
        return Command(
            goto="finalize_report",
            update={"human_approved": False, "human_feedback": f"Loop stopped: max iterations ({max_iter}) reached."}
        )
    else:
        feedback = decision if decision not in ("retry", "r", "no", "n") else "Human requested retry with alternative testcase/fix."
        return Command(
            goto="triage",
            update={"human_approved": False, "human_feedback": str(feedback)}
        )


def finalize_report_node(state: DebuggerState) -> Dict[str, Any]:
    """Node 9: Assemble comprehensive final diagnosis and verification report."""
    test_case = state.get("candidate_test")
    buggy_exec = state.get("buggy_execution", {})
    fix = state.get("proposed_fix")
    fix_exec = state.get("fix_execution", {})
    triage = state.get("triage")
    
    report = {
        "status": "SUCCESS" if (state.get("test_verified") and state.get("fix_verified")) else "PARTIAL",
        "iterations_used": state.get("iteration", 1),
        "triage_category": triage.category if triage else "Unknown",
        "root_cause": state.get("root_cause_hypothesis", "N/A"),
        "failing_test_case": {
            "stdin": test_case.stdin if test_case else "",
            "expected_output": test_case.expected_output if test_case else "",
            "buggy_code_output": buggy_exec.get("stdout", ""),
            "buggy_status": buggy_exec.get("status", ""),
            "proof_verified": state.get("test_verified", False),
        },
        "fix": {
            "explanation": fix.explanation if fix else "",
            "changes_made": fix.changes_made if fix else "",
            "corrected_code": fix.corrected_code if fix else "",
            "verification_passed": state.get("fix_verified", False),
            "verified_output": fix_exec.get("stdout", ""),
        },
        "history": state.get("history", []),
        "human_approved": state.get("human_approved", False),
        "human_feedback": state.get("human_feedback", ""),
    }
    
    return {
        "final_report": report,
        "status": "completed",
    }


# ==============================================================================
# 4. CONDITIONAL ROUTER (Day 1 Concept)
# ==============================================================================

def route_after_test_execution(state: DebuggerState) -> Literal["fix_synthesizer", "test_case_generator", "finalize_report"]:
    """Deterministic conditional router enforcing the user's core restriction.
    
    - If the original code failed on the testcase -> Proceed to fix_synthesizer!
    - If the original code DID NOT fail on the testcase -> We have NOT proven the bug!
      Retry testcase generation if iteration < max_iterations, otherwise finalize report.
    """
    test_verified = state.get("test_verified", False)
    iteration = state.get("iteration", 1)
    max_iter = state.get("max_iterations", 4)
    
    if test_verified:
        return "fix_synthesizer"
    
    # Test case did not make the buggy code fail
    if iteration < max_iter:
        return "test_case_generator"
    
    return "finalize_report"


# ==============================================================================
# 5. GRAPH CONSTRUCTION & COMPILATION (Day 0, 1, 2 Concepts)
# ==============================================================================

def build_debugger_graph(enable_checkpointing: bool = True) -> Any:
    """Build and compile the complete Adversarial Test-Driven Debugger Graph."""
    builder = StateGraph(DebuggerState)
    
    # Register Nodes
    builder.add_node("triage", triage_node)
    builder.add_node("logic_specialist", make_specialist_node("logic"))
    builder.add_node("edge_case_specialist", make_specialist_node("edge_case"))
    builder.add_node("complexity_specialist", make_specialist_node("runtime_and_complexity"))
    builder.add_node("synthesize", synthesize_node)
    builder.add_node("test_case_generator", test_case_generator_node)
    builder.add_node("execution_verifier", execution_verifier_node)
    builder.add_node("fix_synthesizer", fix_synthesizer_node)
    builder.add_node("fix_verifier", fix_verifier_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("finalize_report", finalize_report_node)
    
    # Wire Graph Edges
    builder.add_edge(START, "triage")
    
    # Parallel Fan-Out: triage triggers 3 specialists concurrently (Day 2 Fan-out)
    builder.add_edge("triage", "logic_specialist")
    builder.add_edge("triage", "edge_case_specialist")
    builder.add_edge("triage", "complexity_specialist")
    
    # Parallel Fan-In: all 3 specialists converge into synthesize (Day 2 Fan-in)
    builder.add_edge("logic_specialist", "synthesize")
    builder.add_edge("edge_case_specialist", "synthesize")
    builder.add_edge("complexity_specialist", "synthesize")
    
    builder.add_edge("synthesize", "test_case_generator")
    builder.add_edge("test_case_generator", "execution_verifier")
    
    # Conditional edge enforcing the core restriction
    builder.add_conditional_edges(
        "execution_verifier",
        route_after_test_execution,
        {
            "fix_synthesizer": "fix_synthesizer",
            "test_case_generator": "test_case_generator",
            "finalize_report": "finalize_report",
        }
    )
    
    builder.add_edge("fix_synthesizer", "fix_verifier")
    builder.add_edge("fix_verifier", "human_review")
    
    # human_review returns Command(goto="triage") or Command(goto="finalize_report")
    builder.add_edge("finalize_report", END)
    
    checkpointer = MemorySaver() if enable_checkpointing else None
    return builder.compile(checkpointer=checkpointer)
