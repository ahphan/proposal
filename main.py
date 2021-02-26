import gym
import random
import numpy as np
from IPython.display import clear_output
from time import sleep

random.seed(1234)

streets = gym.make("Taxi-v3").env
streets.render()  # output visualization of environment

def q_learning(learning_rate, discount_factor, exploration, epochs):
    for taxi_run in range(epochs):
        state = streets.reset()
        done = False

        while not done:
            random_value = random.uniform(0, 1)
            if (random_value < exploration):
                action = streets.action_space.sample()  # Explore a random action
            else:
                action = np.argmax(q_table[state])  # Use the action with the highest q-value

            next_state, reward, done, info = streets.step(action)

            prev_q = q_table[state, action]
            next_max_q = np.max(q_table[next_state])
            new_q = (1 - learning_rate) * prev_q + learning_rate * (reward + discount_factor * next_max_q)
            q_table[state, action] = new_q

            state = next_state


def average_trip_length():
    lengths = []
    for tripnum in range(1, 11):  # Complete 10 trials
        state = streets.reset()
        done = False
        trip_length = 0

        while not done and trip_length < 25:  # Maximum number of steps Taxi can take: 25
            action = np.argmax(q_table[state])
            next_state, reward, done, info = streets.step(action)
            clear_output(wait=True)
            state = next_state
            trip_length += 1
        lengths.append(trip_length)
    avg_len = sum(lengths) / 10
    return avg_len

q_table = np.zeros([streets.observation_space.n, streets.action_space.n])  # a 2D array that represent every possible state and action in the virtual space and initialize all of them to 0
learning_rate = 0.5
discount_factor = 0.9
exploration = 0.1
epochs = 1000  # explore environment 1000 times
difdis = []

for j in range(1, 10):
        q_learning(learning_rate, discount_factor, exploration, epochs)
        difdis.append(average_trip_length())

print(sum(difdis)/10)  # average number of steps it takes driver to complete the task
