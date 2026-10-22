"""Interactive runner and CLI for the Adversarial Test-Driven Debugger.

Supports:
- Live streaming execution (`stream_mode='updates'`)
- Real-time node-by-node updates
- Human-in-the-loop interactive review & resume with `Command(resume=...)`
- Automated test mode for benchmark suites
- Custom code and problem statement inputs
"""

import argparse
import sys
import os
import json
import time

# Ensure safe utf-8 stdout on Windows console
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from langgraph.types import Command
from benchmarks import BENCHMARKS, get_benchmark
from debugger_engine import build_debugger_graph


# ANSI Color formatting for terminal wow-factor
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
MAGENTA = "\033[95m"
BOLD = "\033[1m"
RESET = "\033[0m"


def print_banner():
    banner = f"""{CYAN}{BOLD}
================================================================================
          ADVERSARIAL TEST-DRIVEN AI DEBUGGER (CP & LEETCODE AGENT)
================================================================================{RESET}
  * Incorporates Day 0 (Graph State), Day 1 (Routing & Bounded Loop),
    and Day 2 (Parallel Reducers, Streaming, and Human-In-The-Loop).
  * STRICT REQUIREMENT: No fix accepted without a verified failing counter-example!
================================================================================
"""
    print(banner)


def stream_debug_session(
    problem: str,
    code: str,
    thread_id: str = "cp_debugger_session_1",
    auto_approve: bool = False,
    max_iterations: int = 4,
):
    """Run a full debug session with live streaming updates and human-in-the-loop review."""
    graph = build_debugger_graph(enable_checkpointing=True)
    thread_config = {"configurable": {"thread_id": thread_id}}
    
    initial_state = {
        "problem_statement": problem,
        "original_code": code,
        "language": "python",
        "iteration": 0,
        "max_iterations": max_iterations,
        "parallel_diagnoses": [],
        "history": [],
    }
    
    print(f"\n{BOLD}{YELLOW}>>> Starting Live Streaming Execution (stream_mode='updates') <<<{RESET}\n")
    
    current_input = initial_state
    
    while True:
        interrupted = False
        interrupt_payload = None
        
        # Stream updates from the graph
        for chunk in graph.stream(current_input, config=thread_config, stream_mode="updates"):
            for node_name, update in chunk.items():
                print(f"{CYAN}--- [Node: {node_name.upper()}] ---{RESET}")
                
                if node_name == "triage":
                    triage = update.get("triage")
                    if triage:
                        print(f"  {BOLD}Category:{RESET} {triage.category}")
                        print(f"  {BOLD}Summary:{RESET} {triage.summary}")
                        print(f"  {BOLD}Suspected:{RESET} {triage.suspected_line_or_block}")
                
                elif node_name in ("logic_specialist", "edge_case_specialist", "complexity_specialist"):
                    diags = update.get("parallel_diagnoses", [])
                    for d in diags:
                        print(f"  {MAGENTA}Specialist Analysis:{RESET} {d}")
                
                elif node_name == "synthesize":
                    print(f"  {GREEN}Hypothesis formulated from parallel specialist synthesis.{RESET}")
                
                elif node_name == "test_case_generator":
                    test_case = update.get("candidate_test")
                    if test_case:
                        print(f"  {YELLOW}Generated Counter-Example Test Case:{RESET}")
                        print(f"    Stdin:\n      {test_case.stdin.replace(chr(10), chr(10) + '      ')}")
                        print(f"    Expected Output:\n      {test_case.expected_output}")
                        print(f"    Why it should fail:\n      {test_case.explanation}")
                
                elif node_name == "execution_verifier":
                    verified = update.get("test_verified", False)
                    exec_info = update.get("buggy_execution", {})
                    if verified:
                        print(f"  {RED}{BOLD}>> PROVEN FAILURE ON ORIGINAL CODE! <<{RESET}")
                        print(f"    Actual Buggy Stdout: '{exec_info.get('stdout')}' (Status: {exec_info.get('status')})")
                        print(f"    Constraint verified: Code actually fails on this testcase!")
                    else:
                        print(f"  {YELLOW}>> Test Case did NOT fail on original code. Retrying test generation...{RESET}")
                
                elif node_name == "fix_synthesizer":
                    fix = update.get("proposed_fix")
                    if fix:
                        print(f"  {GREEN}Synthesized Fix:{RESET} {fix.explanation}")
                        print(f"  {GREEN}Changes:{RESET} {fix.changes_made}")
                
                elif node_name == "fix_verifier":
                    passed = update.get("fix_verified", False)
                    fix_exec = update.get("fix_execution", {})
                    if passed:
                        print(f"  {GREEN}{BOLD}>> FIX VERIFIED! Corrected code passes the failing test case. <<{RESET}")
                        print(f"    Verified Output: '{fix_exec.get('stdout')}'")
                    else:
                        print(f"  {RED}Fix failed execution verification.{RESET}")
                
                elif node_name == "finalize_report":
                    report = update.get("final_report", {})
                    print(f"\n{BOLD}{GREEN}================ FINAL DEBUG REPORT ================{RESET}")
                    print(f"Status: {report.get('status')}")
                    print(f"Iterations: {report.get('iterations_used')}")
                    print(f"Root Cause: {report.get('root_cause')}")
                    print(f"\n{BOLD}Failing Test Case Proven:{RESET}")
                    ftc = report.get("failing_test_case", {})
                    print(f"  Stdin: {repr(ftc.get('stdin'))}")
                    print(f"  Expected: {repr(ftc.get('expected_output'))}")
                    print(f"  Buggy Output: {repr(ftc.get('buggy_code_output'))}")
                    print(f"\n{BOLD}Corrected Code:{RESET}\n{report.get('fix', {}).get('corrected_code')}")
                    print(f"{BOLD}{GREEN}===================================================={RESET}\n")
                
                print()
        
        # Check current state for interrupts (Human in the Loop)
        state_snapshot = graph.get_state(thread_config)
        
        if state_snapshot.next and "human_review" in state_snapshot.next:
            interrupted = True
            tasks = state_snapshot.tasks
            interrupt_payload = tasks[0].interrupts[0].value if (tasks and tasks[0].interrupts) else {}
        
        if interrupted:
            print(f"{YELLOW}{BOLD}>>> [HUMAN-IN-THE-LOOP CHECKPOINT REACHED] <<<{RESET}")
            print(f"The agent has diagnosed the defect and proved it with an executable testcase.")
            print(f"Review Payload:")
            print(json.dumps(interrupt_payload, indent=2))
            
            if auto_approve:
                user_decision = "approve"
                print(f"\n{GREEN}[Auto-Approve Enabled] Resuming with decision: 'approve'{RESET}")
            else:
                try:
                    user_decision = input(f"\n{BOLD}Human Reviewer -> Type 'approve', 'retry', or feedback: {RESET}").strip()
                    if not user_decision:
                        user_decision = "approve"
                except (EOFError, KeyboardInterrupt):
                    user_decision = "approve"
            
            # Resume graph using Command(resume=decision)
            current_input = Command(resume=user_decision)
            continue
        
        # Graph execution has fully terminated
        break
    
    return graph.get_state(thread_config).values


def run_benchmark_suite():
    """Run all benchmark cases in automated verification mode."""
    print(f"\n{BOLD}{MAGENTA}>>> RUNNING COMPREHENSIVE BENCHMARK VERIFICATION SUITE <<<{RESET}\n")
    results = []
    
    for b in BENCHMARKS:
        print(f"\n{'='*70}")
        print(f"Testing Benchmark: {BOLD}{b['title']}{RESET} ({b['id']})")
        print(f"{'='*70}")
        
        state = stream_debug_session(
            problem=b["problem_statement"],
            code=b["buggy_code"],
            thread_id=f"benchmark_{b['id']}_{int(time.time())}",
            auto_approve=True,
            max_iterations=3,
        )
        
        report = state.get("final_report", {})
        status = report.get("status")
        test_case = report.get("failing_test_case", {})
        fix = report.get("fix", {})
        
        passed = (status == "SUCCESS") and test_case.get("proof_verified", False) and fix.get("verification_passed", False)
        
        results.append({
            "id": b["id"],
            "title": b["title"],
            "passed": passed,
            "status": status,
            "proven_failing_stdin": test_case.get("stdin"),
            "expected_output": test_case.get("expected_output"),
            "buggy_output": test_case.get("buggy_code_output"),
        })
    
    print(f"\n{BOLD}{GREEN}================ BENCHMARK SUITE SUMMARY ================{RESET}")
    all_passed = True
    for r in results:
        mark = "[PASS]" if r["passed"] else "[FAIL]"
        color = GREEN if r["passed"] else RED
        print(f"{color}{mark} - {r['title']}{RESET}")
        print(f"    Test Case Input: {repr(r['proven_failing_stdin'])}")
        print(f"    Expected: {repr(r['expected_output'])} | Buggy Output: {repr(r['buggy_output'])}")
        if not r["passed"]:
            all_passed = False
    print(f"{BOLD}{GREEN}========================================================={RESET}")
    return all_passed


def main():
    parser = argparse.ArgumentParser(description="Adversarial Test-Driven Debugger CLI")
    parser.add_argument("--benchmark", type=str, default="knapsack_01", help="Benchmark ID to run (e.g. knapsack_01, longest_increasing_subsequence, rotated_sorted_array, house_robber)")
    parser.add_argument("--test-all", action="store_true", help="Run the entire benchmark suite")
    parser.add_argument("--auto-approve", action="store_true", help="Automatically approve human review checkpoint")
    parser.add_argument("--code-file", type=str, help="Path to Python file containing code to debug")
    parser.add_argument("--problem-file", type=str, help="Path to text file containing problem statement")
    parser.add_argument("--json-file", type=str, help="Path to JSON file containing problem_statement and buggy_code")
    
    args = parser.parse_args()
    print_banner()
    
    if args.test_all:
        success = run_benchmark_suite()
        sys.exit(0 if success else 1)
    
    if args.json_file:
        with open(args.json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        problem = data.get("problem_statement", "")
        code = data.get("buggy_code", "")
        title = data.get("title", "Custom JSON Problem")
        print(f"{BOLD}Loaded from JSON:{RESET} {title}\n")
    elif args.code_file and args.problem_file:
        with open(args.problem_file, "r", encoding="utf-8") as f:
            problem = f.read()
        with open(args.code_file, "r", encoding="utf-8") as f:
            code = f.read()
        title = "Custom User Problem"
        print(f"{BOLD}Loaded Custom Files:{RESET} {args.code_file}\n")
    else:
        b = get_benchmark(args.benchmark)
        problem = b["problem_statement"]
        code = b["buggy_code"]
        title = b["title"]
        print(f"{BOLD}Selected Benchmark:{RESET} {title}\n")
    
    stream_debug_session(
        problem=problem,
        code=code,
        thread_id=f"session_{int(time.time())}",
        auto_approve=args.auto_approve,
    )


if __name__ == "__main__":
    main()
