"""Real-world LeetCode and Codeforces benchmark problems and buggy implementations.

Each benchmark provides:
- problem_title: Name and source
- problem_statement: Full problem specification, input/output format, and constraints
- canonical_solution: Correct reference solution
- buggy_code: Code with a subtle bug common in competitive programming
- bug_category: Expected triage category ("logic_wrong_answer", "complexity_edge_case", etc.)
- known_failing_stdin: A test case on which the buggy code fails
- expected_stdout: The correct output on that failing test case
- bug_description: Explanation of why the bug occurs
"""

from typing import Dict, Any, List

BENCHMARKS: List[Dict[str, Any]] = [
    {
        "id": "knapsack_01",
        "title": "LeetCode 416 / CSES: 0/1 Knapsack Problem",
        "category": "logic_wrong_answer",
        "problem_statement": """Given n items, each with a weight and a value, and a knapsack of capacity W.
Determine the maximum value that can be put into the knapsack such that the total weight does not exceed capacity.
CRITICAL CONSTRAINT: Each item can be picked AT MOST ONCE (0/1 Knapsack).

Input Format:
First line: two integers n and capacity
Next n lines: two integers weight and value for each item

Output Format:
Single integer: maximum achievable value within capacity.""",
        "buggy_code": """n, capacity = map(int, input().split())
items = [tuple(map(int, input().split())) for _ in range(n)]

dp = [0] * (capacity + 1)
for weight, value in items:
    for current in range(weight, capacity + 1):
        dp[current] = max(dp[current], dp[current - weight] + value)

print(dp[capacity])""",
        "canonical_solution": """n, capacity = map(int, input().split())
items = [tuple(map(int, input().split())) for _ in range(n)]

dp = [0] * (capacity + 1)
for weight, value in items:
    for current in range(capacity, weight - 1, -1):
        dp[current] = max(dp[current], dp[current - weight] + value)

print(dp[capacity])""",
        "known_failing_stdin": "1 6\n3 4",
        "expected_stdout": "4",
        "bug_description": "The inner loop runs forward: `range(weight, capacity + 1)`. This allows the current item to be used multiple times in the same iteration (Unbounded Knapsack). For 1 item of weight 3 and value 4 with capacity 6, the buggy code selects the item twice for value 8, instead of the correct 0/1 answer 4.",
    },
    {
        "id": "longest_increasing_subsequence",
        "title": "LeetCode 300 / Codeforces: Longest Increasing Subsequence (LIS)",
        "category": "logic_wrong_answer",
        "problem_statement": """Given an integer array nums, return the length of the longest strictly increasing subsequence.
A subsequence is a sequence that can be derived from an array by deleting some or no elements without changing the order of the remaining elements.

Input Format:
First line: single integer n (number of elements)
Second line: n space-separated integers representing nums

Output Format:
Single integer: length of longest strictly increasing subsequence.""",
        "buggy_code": """n = int(input().strip())
nums = list(map(int, input().split()))

if not nums:
    print(0)
else:
    # Buggy greedy attempt: only tracks the current streak of increasing adjacent elements
    # or fails to consider non-adjacent optimal branches
    dp = [1] * n
    for i in range(1, n):
        if nums[i] > nums[i - 1]:
            dp[i] = dp[i - 1] + 1
        else:
            dp[i] = 1
    print(max(dp))""",
        "canonical_solution": """n = int(input().strip())
nums = list(map(int, input().split()))

if not nums:
    print(0)
else:
    dp = [1] * n
    for i in range(n):
        for j in range(i):
            if nums[j] < nums[i]:
                dp[i] = max(dp[i], dp[j] + 1)
    print(max(dp))""",
        "known_failing_stdin": "6\n10 9 2 5 3 7",
        "expected_stdout": "3",
        "bug_description": "The code confuses contiguous increasing subarray with non-contiguous increasing subsequence. For [10, 9, 2, 5, 3, 7], the longest increasing subsequence is [2, 5, 7] or [2, 3, 7] of length 3, but the buggy adjacent-only code resets on 3 and outputs 2.",
    },
    {
        "id": "rotated_sorted_array",
        "title": "LeetCode 33 / Codeforces: Search in Rotated Sorted Array",
        "category": "logic_wrong_answer",
        "problem_statement": """Given an integer array nums sorted in ascending order (with distinct values) and possibly rotated at an unknown pivot index, and a target value.
Find the 0-based index of target in nums, or return -1 if target is not in nums.
Algorithm should run in O(log n) time.

Input Format:
First line: n and target
Second line: n space-separated integers

Output Format:
Single integer: 0-based index of target, or -1 if not found.""",
        "buggy_code": """n, target = map(int, input().split())
nums = list(map(int, input().split()))

left = 0
right = n - 1
ans = -1

while left <= right:
    mid = (left + right) // 2
    if nums[mid] == target:
        ans = mid
        break
    
    # Buggy condition: strictly greater instead of greater than or equal
    # Fails when left == mid (e.g. 2 elements)
    if nums[left] < nums[mid]:
        if nums[left] <= target < nums[mid]:
            right = mid - 1
        else:
            left = mid + 1
    else:
        if nums[mid] < target <= nums[right]:
            left = mid + 1
        else:
            right = mid - 1

print(ans)""",
        "canonical_solution": """n, target = map(int, input().split())
nums = list(map(int, input().split()))

left = 0
right = n - 1
ans = -1

while left <= right:
    mid = (left + right) // 2
    if nums[mid] == target:
        ans = mid
        break
    
    # Correct: nums[left] <= nums[mid] handles the 2-element case where left == mid
    if nums[left] <= nums[mid]:
        if nums[left] <= target < nums[mid]:
            right = mid - 1
        else:
            left = mid + 1
    else:
        if nums[mid] < target <= nums[right]:
            left = mid + 1
        else:
            right = mid - 1

print(ans)""",
        "known_failing_stdin": "2 1\n3 1",
        "expected_stdout": "1",
        "bug_description": "When left == mid (which happens in any 2-element subarray), `nums[left] < nums[mid]` evaluates to False, misclassifying the left half as unsorted and taking the wrong branch. For nums=[3, 1] and target=1, the buggy code sets right = mid - 1 = -1 and returns -1 instead of index 1.",
    },
    {
        "id": "house_robber",
        "title": "LeetCode 198: House Robber / Max Non-Adjacent Sum",
        "category": "complexity_edge_case",
        "problem_statement": """You are a professional robber planning to rob houses along a street. Each house has a certain amount of money stashed.
Adjacent houses have security systems connected and will automatically contact the police if two adjacent houses are broken into on the same night.
Given an integer array nums representing the amount of money of each house, return the maximum amount of money you can rob tonight without alerting the police.

Input Format:
First line: single integer n
Second line: n space-separated integers representing money in each house

Output Format:
Single integer: maximum amount of money that can be robbed.""",
        "buggy_code": """n = int(input().strip())
nums = list(map(int, input().split()))

# Buggy code: crashes on n=1 or assumes n >= 2 without base condition,
# and initializes dp array with rigid indexing that fails on short arrays
dp = [0] * n
dp[0] = nums[0]
dp[1] = max(nums[0], nums[1])
for i in range(2, n):
    dp[i] = max(dp[i - 1], dp[i - 2] + nums[i])

print(dp[-1])""",
        "canonical_solution": """n = int(input().strip())
nums = list(map(int, input().split()))

if n == 0:
    print(0)
elif n == 1:
    print(nums[0])
else:
    dp = [0] * n
    dp[0] = nums[0]
    dp[1] = max(nums[0], nums[1])
    for i in range(2, n):
        dp[i] = max(dp[i - 1], dp[i - 2] + nums[i])
    print(dp[-1])""",
        "known_failing_stdin": "1\n100",
        "expected_stdout": "100",
        "bug_description": "The buggy code unconditionally executes `dp[1] = max(nums[0], nums[1])` which raises `IndexError: list assignment index out of range` whenever n=1.",
    },
]


def get_benchmark(benchmark_id: str) -> Dict[str, Any]:
    """Retrieve benchmark problem by ID."""
    for b in BENCHMARKS:
        if b["id"] == benchmark_id:
            return b
    raise ValueError(f"Unknown benchmark id: {benchmark_id}. Available: {[b['id'] for b in BENCHMARKS]}")
