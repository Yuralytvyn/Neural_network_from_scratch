
import numpy as np

inputs = np.random.rand(100)
correct_answer = np.array([1, 0])

arr_of_weights_for_inputs = np.random.rand(30, 100)
arr_of_weights_for_first_hidden = np.random.rand(15, 30)
arr_of_weights_for_outputs = np.random.rand(2, 15)

bias_1 = np.random.rand(30)
bias_2 = np.random.rand(15)
bias_3 = np.random.rand(2)

for i in range(1000):

    # Forward pass
    z1 = arr_of_weights_for_inputs @ inputs + bias_1
    hidden_layer_1 = np.maximum(0, z1)

    z2 = arr_of_weights_for_first_hidden @ hidden_layer_1 + bias_2
    hidden_layer_2 = np.maximum(0, z2)

    z3 = arr_of_weights_for_outputs @ hidden_layer_2 + bias_3
    z3 = z3 - np.max(z3)

    exp_z3 = np.exp(z3)
    outputs = exp_z3 / np.sum(exp_z3)

    loss = -np.dot(correct_answer, np.log(outputs))

    # Backpropagation
    delta_3 = outputs - correct_answer
    output_gradient = np.outer(delta_3, hidden_layer_2)

    delta_2 = arr_of_weights_for_outputs.T @ delta_3
    relu_der_2 = np.where(z2 > 0, 1, 0)
    delta_2 = delta_2 * relu_der_2
    gradient_2 = np.outer(delta_2, hidden_layer_1)

    delta_1 = arr_of_weights_for_first_hidden.T @ delta_2
    relu_der_1 = np.where(z1 > 0, 1, 0)
    delta_1 = delta_1 * relu_der_1
    gradient_1 = np.outer(delta_1, inputs)

    # Update weights
    arr_of_weights_for_outputs -= 0.01 * output_gradient
    arr_of_weights_for_first_hidden -= 0.01 * gradient_2
    arr_of_weights_for_inputs -= 0.01 * gradient_1

    # Update biases
    bias_3 -= 0.01 * delta_3
    bias_2 -= 0.01 * delta_2
    bias_1 -= 0.01 * delta_1


