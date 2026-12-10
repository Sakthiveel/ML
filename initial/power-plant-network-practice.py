"""
PRACTICE: Build a network using only linear calculations

QUESTION
Use the familiar power-plant measurements to predict electrical power in MW.
This time, build the prediction in TWO stages instead of one weighted sum.
Write the neuron calculations, loss, and training loop yourself.
The data-loading setup is provided so you can focus on the network.

THE NETWORK
Four measurements -> two hidden neurons -> one output neuron -> predicted power

Input measurements, in order:
    temperature, exhaust vacuum, air pressure, humidity

Hidden neuron 1:
    Receives all FOUR measurements.
    Has its own four weights and one base value.
    Produces ONE intermediate number.

Hidden neuron 2:
    Also receives all FOUR measurements.
    Has a DIFFERENT set of four weights and its own base value.
    Produces ONE intermediate number.

Output neuron:
    Receives the TWO numbers produced by the hidden neurons.
    Has two weights and one base value.
    Produces predicted power in MW.

There are 13 learned numbers: 5 for each hidden neuron and 3 for the output.
The input measurements are supplied data, not extra learned parameters.

WHAT HAPPENS INSIDE A NEURON?
Use your familiar weighted sum plus a base value.
There is no sigmoid, classification, or log loss in this exercise.
The output of each hidden neuron becomes an input to the output neuron.

WHAT ARE THE HIDDEN NEURONS LEARNING?
Think of their outputs as two learned features. We do not have correct answers
for those intermediate features, and do not give them separate losses.
Compare ONLY the final predicted power with the actual recorded power.
That one loss is used to adjust the parameters of ALL THREE neurons together.
Autograd can differentiate through the connected calculations.

LIMIT OF THIS EXERCISE
With only linear calculations, these layers are mathematically equivalent to
one linear regression. Do not expect extra layers alone to fit more complex
patterns. The purpose here is to learn how neurons connect and train together.
A nonlinear activation can be a separate lesson after this works.

YOUR TASKS
1. Choose float initial guesses for all three neurons' weights and base values.
   Use small, different, nonzero weight guesses; avoid all-zero weights.
2. For one observation, calculate both hidden neuron outputs.
3. Use those two outputs to calculate the final predicted power.
4. Repeat for the training observations and write mean squared error loss.
5. Differentiate the final loss with respect to every learned parameter.
6. Write gradient descent. Calculate all gradients before updating parameters.
   Start with a small learning rate; the old model's setting may not work here.
7. Print starting loss, progress, final loss, and a few actual/predicted pairs.

Start with steps 1-3. Get one prediction working before writing training.
You decide how to store the parameters and organize your functions.
No network implementation or learned parameters are supplied.

DATA
The helper prepares the first 50 records. Leave the helper as it is.
inputs[index] contains four prepared measurements for one observation.
actual_power_outputs[index] contains its recorded power output in MW.
The preparation settings are only needed later if you save the network.

Source: UCI Combined Cycle Power Plant, Pinar Tufekci and Heysem Kaya (2014).
License: CC BY 4.0. https://doi.org/10.24432/C5002N

RUN IN WSL
    cd /home/shakthi/documents/ml/initial
    source /home/shakthi/documents/ml/.venv/bin/activate
    python3 power-plant-network-practice.py
"""

import autograd.numpy as np
from autograd import grad
from power_plant_data import load_training_data
import random

TRAINING_RECORDS = 50
inputs, actual_power_outputs, preparation = load_training_data(TRAINING_RECORDS)

print(f'Loaded {len(inputs)} observations, each with four measurements.')
print('Measurement order: temperature, exhaust vacuum, air pressure, humidity')
print('First prepared observation:', inputs[0])
print('Its actual power output:', actual_power_outputs[0], 'MW')

# YOUR CODE STARTS HERE
# First: choose each neuron's weights and base value.
# Then: calculate the two hidden outputs and final prediction for inputs[0].

# [temperature, exhaust_vacuum, air_pressure, humidity] = inputs[index]

def get_random_float(start, end):
    return random.uniform(start, end)

class Neuron:
    def __init__(self):
        self.w_temperature = get_random_float(2, 70)
        self.w_exhaust = get_random_float(1, 20)
        self.w_air_pressure = get_random_float(1, 80)
        self.w_humidity = get_random_float(0, 30)
        self.base = get_random_float(1,10)

    def calulate_output(self,input):
          [temperature, exhaust_vacuum, air_pressure, humidity] = input
          return temperature * self.w_temperature + exhaust_vacuum * self.w_exhaust +  air_pressure * self.w_air_pressure + humidity * self.w_humidity + self.base
    



class OutputNeuron:
     def __init__(self):
          self.w1 = get_random_float(0,2)
          self.w2 = get_random_float(0,1)
          self.base = get_random_float(0,5)

     def calculate(self, hidden_outputs):
          return hidden_outputs[0] * self.w1 + hidden_outputs[1] * self.w2 + self.base


class NeuralNetwork:
     def __init__(self,inputs):
          self.inputs = inputs
          self.neuron_1 = Neuron()
          self.neuron_2 = Neuron()
          self.hidden_neuron = OutputNeuron()
     def cost_functions(self):
           sum_of_squarred_erros = 0
           for index, input in enumerate(inputs):
                neuron_1_output = self.neuron_1(input)
                neuron_2_output = self.neuron_2(input)
                predicted_ouput = self.hidden_neuron([neuron_1_output, neuron_2_output])
                error = actual_power_outputs[index] - predicted_ouput
                sum_of_squarred_erros += error ** 2
           return sum_of_squarred_erros/len(inputs)
     def training(self):
          