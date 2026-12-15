import numpy as np
# z = 0
# for i in range(len(w)):
#     z += x[i] * w[i]
def compute_output_vector(w, x):
    z = np.dot(w, x)
    return np.sign(z)
