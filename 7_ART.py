import numpy as np

# Input patterns
X = np.array([
    [1, 1, 0, 0],
    [1, 0, 0, 0],
    [0, 0, 1, 1],
    [0, 0, 1, 0]
])

# Vigilance parameter
vigilance = 0.5

# Empty clusters
clusters = []

# ART Clustering
for pattern in X:

    matched = False

    for i, cluster in enumerate(clusters):

        # Similarity measure
        similarity = np.sum(pattern == cluster) / len(pattern)

        if similarity >= vigilance:
            print(f"Pattern {pattern} belongs to Cluster {i+1}")
            matched = True
            break

    # Create new cluster
    if not matched:
        clusters.append(pattern)
        print(f"Pattern {pattern} creates new Cluster {len(clusters)}")

# Final clusters
print("\nClusters:")
for i, c in enumerate(clusters):
    print(f"Cluster {i+1}: {c}")