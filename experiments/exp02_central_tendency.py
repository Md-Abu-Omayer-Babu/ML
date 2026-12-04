import numpy as np
from statistics import mean, median, mode, variance, stdev

data = [12, 15, 12, 18, 20, 22, 15, 12, 25, 30]

print("Central tendency")
print("Mean:  ", mean(data))
print("Median:", median(data))
print("Mode:  ", mode(data))

print("\nDispersion")
print("Variance:", variance(data))
print("Std dev: ", stdev(data))

print("\nWith NumPy")
print("Mean:  ", np.mean(data))
print("Median:", np.median(data))
print("Variance:", np.var(data))
print("Std dev: ", np.std(data))
