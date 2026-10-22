# Maximum sum of subarray of size at most k
# Bug: Fails when all elements are negative because max_sum is initialized to 0!
n, k = map(int, input().split())
nums = list(map(int, input().split()))

# Buggy initialization: 0 instead of -float('inf') or max(nums)
max_sum = 0
for length in range(1, k + 1):
    current = sum(nums[:length])
    if current > max_sum:
        max_sum = current
    for i in range(length, n):
        current += nums[i] - nums[i - length]
        if current > max_sum:
            max_sum = current

print(max_sum)
