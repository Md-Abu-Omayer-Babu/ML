import math
import statistics
import numpy as np
from scipy import stats

nums = [2, 4, 4, 4, 5, 5, 7, 9]

print("math.sqrt(16):     ", math.sqrt(16))
print("math.factorial(5): ", math.factorial(5))
print("statistics.mean:   ", statistics.mean(nums))
print("statistics.mode:   ", statistics.mode(nums))
print("numpy mean/std:    ", np.mean(nums), np.std(nums))
print("scipy skew/kurtosis:", stats.skew(nums), stats.kurtosis(nums))
print("scipy t-test:      ", stats.ttest_1samp(nums, 5))
