
import numpy as np

L0 = np.random.rand(100)
correct_answer = np.array([1, 0])

W1 = np.random.rand(30, 100)
W2 = np.random.rand(15, 30)
W3 = np.random.rand(2, 15)

b_1 = np.random.rand(30)
b_2 = np.random.rand(15)
b_3 = np.random.rand(2)

for i in range(1000):

    # Forward pass
    z1 = W1 @ L0 + b_1
    L1 = np.maximum(0, z1)

    z2 = W2 @ L1 + b_2
    L2 = np.maximum(0, z2)

    z3 = W3 @ L2 + b_3
    z3 = z3 - np.max(z3)

    exp_z3 = np.exp(z3)
    L3 = exp_z3 / np.sum(exp_z3)

    loss = -np.dot(correct_answer, np.log(L3))

    # Backpropagation
    delta_3 = L3 - correct_answer
    output_gradient = np.outer(delta_3, L2)

    delta_2 = W3.T @ delta_3
    relu_der_2 = np.where(z2 > 0, 1, 0)
    delta_2 = delta_2 * relu_der_2
    gradient_2 = np.outer(delta_2, L1)

    delta_1 = W2.T @ delta_2
    relu_der_1 = np.where(z1 > 0, 1, 0)
    delta_1 = delta_1 * relu_der_1
    gradient_1 = np.outer(delta_1, L0)

    # Update weights
    W3 -= 0.01 * output_gradient
    W2 -= 0.01 * gradient_2
    W1 -= 0.01 * gradient_1

    # Update biases
    b_3 -= 0.01 * delta_3
    b_2 -= 0.01 * delta_2
    b_1 -= 0.01 * delta_1


