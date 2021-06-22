import gym
import random
import matplotlib.pyplot as plt
import numpy as np
#from IPython.display import clear_output
from time import sleep

#state = taxi_row * 5 + taxi_col * 5 + pass_loc * 4 + dest_loc


class particleSwarmOptimization():
    def __init__(self, fitnessFunction, bounds, numParticles, omega, v, phiL, phiG):
        self.bestGlobalFitness = -np.inf
        self.bestGlobalPos = []
        self.fitnessFunction = fitnessFunction
        self.bounds = bounds
        self.swarm = []  # create swarm
        pick = int(np.random.uniform(0, 3))
        drop = int(np.random.uniform(0, 3))
        while pick == drop:
            drop = int(np.random.uniform(0, 3))

        for i in range(numParticles):
            self.swarm.append(Particle(bounds, omega, v, phiL, phiG, pick, drop))

    def maximize(self, maxIterations, target):
        pos = []
        bestGlobalFitness = -np.inf
        bestGlobalPos = []
        # Optimisation loop
        for i in range(1, maxIterations):
            # Evaluate each particles fitness
            for p in self.swarm:
                #globalMax = self.fitnessFunction(env.encode(p.position[0], p.position[1], p.position[2], p.position[3]), 1)
                fitness = p.evaluate(self.fitnessFunction)
                # Determine if current particle is new global best
                if fitness > bestGlobalFitness:
                    bestGlobalPos = p.bestPos.copy()
                    bestGlobalFitness = p.bestFitness
            # Update velocity and positions
            for p in self.swarm:
                p.updateVelocity(bestGlobalPos)
                p.updatePosition(self.bounds)
                # Resample best to see if environment is solved
            # bestGlobalFitness = self.fitnessFunction(bestGlobalPos, 2)
            print('Iteration: ' + str(i) + ' Global best: ' + str(bestGlobalFitness))
            if bestGlobalFitness > target:
                return i
        return i  # failed to solve

class Particle:
    def __init__(self, bounds, omega, v, phiL, phiG, pick, drop):
        self.bestFitness = -np.inf
        self.bestPos = []
        self.omega, self.phiL, self.phiG = omega, phiL, phiG
        self.position = [int(np.random.uniform(low=bounds[0], high=bounds[1])), int(np.random.uniform(low=bounds[0], high=bounds[1])), pick, drop]
        self.history = []
        while self.position[2] == self.position[3]:
            self.position[3] = int(np.random.uniform(0, 3))
        print(self.position[0], self.position[1], self.position[2], self.position[3])
        self.velocity = np.round(np.random.uniform(low=0, high=v, size=2))

    def evaluate(self, fitnessFunction):
        fitness = fitnessFunction(env.encode(self.position[0], self.position[1], self.position[2], self.position[3]), 2)
        if fitness > self.bestFitness:
            self.bestPos = self.position.copy()
            self.bestFitness = fitness
        else:
            self.bestFitness = fitnessFunction(env.encode(self.bestPos[0], self.bestPos[1], self.bestPos[2], self.bestPos[3]), 2)

        return self.bestFitness

    def updateVelocity(self, globalBest):
        for i in range(0, 2):
            bestPosDiff = (self.bestPos[i] - self.position[i])
            velLocal = self.phiL * np.random.random() * bestPosDiff
            bestGlobDiff = (globalBest[i] - self.position[i])
            velGlobal = self.phiG * np.random.random() * bestGlobDiff
            self.velocity[i] = int(self.omega * self.velocity[i] + velLocal + velGlobal)

        # update the particle position
    def updatePosition(self, bounds):
        for i in range(0, 2):
            self.position[i] = abs(int(self.position[i] + self.velocity[i]))
            if self.position[i] < bounds[0]:
                self.position[i] = bounds[0]
            elif self.position[i] > bounds[1]:
                self.position[i] = bounds[1]
        #self.position[self.position < bounds[0]] = bounds[0]
        #self.position[self.position > bounds[1]] = bounds[1]


def qLearn(state, alpha, gamma, epsilon, start, end):
    cReward = 0
    for step in range(100):
        exp_exp_tradeoff = random.uniform(0, 1)  # choose a random number

        # If this number > epsilon, select the action corresponding to the biggest Q value for this state (Exploitation)
        if exp_exp_tradeoff > epsilon:
            action = np.argmax(Q[state, :])
            # Else choose a random action (Exploration)
        else:
            action = env.action_space.sample()

        # Perform the action (a) and observe the outcome state(s') and reward (r)
        new_state, reward, done, info = env.env.step(action)

        #if action == 4 and state == calcLocation(start, end):
        #    reward = 5

        #env.env.render()
        # Update the Q table using the Bellman equation: Q(s,a):= Q(s,a) + lr [R(s,a) + gamma * max Q(s',a') - Q(s,a)]
        Q[state, action] = Q[state, action] + alpha * (reward + gamma * np.max(Q[new_state, :]) - Q[state, action])

        if done == True:
            break
        cReward += reward
        #print(reward)
    return cReward

def fitnessFunc(state, gPosition):
    if gPosition == 1:
        globalMax = np.where(Q == np.amax(Q))
        if len(globalMax[0]) > 1:
            return [globalMax[0][0], globalMax[1][0]]  # Return the index of the maximum global value
        else:
            return globalMax
    elif gPosition == 2:  # Return the maximum local value
        return np.amax(Q[state, :])
    else:
        return np.where(Q[state, :] == np.amax(Q[state, :]))  # Return the index of local maximum


def train(state):
    train_episodes = 2000  # Total train episodes
    max_steps = 50  # Max steps per episode
    alpha = 0.7  # Learning rate
    gamma = 0.618  # Discounting rate

    epsilon = 1  # Exploration rate
    max_epsilon = 1  # Exploration probability at start
    min_epsilon = 0.01  # Minimum exploration probability
    decay_rate = 0.01  # Exponential decay rate for exploration prob

    training_rewards = []  # list of rewards

    for episode in range(train_episodes):
        #state = env.reset()  # Reset the environment
        cumulative_training_rewards = 0

        for step in range(max_steps):
            # Choose an action (a) among the possible states (s)
            exp_exp_tradeoff = random.uniform(0, 1)  # choose a random number

            # If this number > epsilon, select the action corresponding to the biggest Q value for this state (Exploitation)
            if exp_exp_tradeoff > epsilon:
                action = np.argmax(Q[state, :])
                # Else choose a random action (Exploration)
            else:
                action = env.action_space.sample()

            # Perform the action (a) and observe the outcome state(s') and reward (r)
            new_state, reward, done, info = env.env.step(action)

            # Update the Q table using the Bellman equation: Q(s,a):= Q(s,a) + lr [R(s,a) + gamma * max Q(s',a') - Q(s,a)]
            Q[state, action] = Q[state, action] + alpha * (reward + gamma * np.max(Q[new_state, :]) - Q[state, action])
            cumulative_training_rewards += reward  # increment the cumulative reward
            state = new_state  # Update the state

            env.env.render()
            # If we reach the end of the episode
            if done == True:
                print("Cumulative reward for episode {}: {}".format(episode, cumulative_training_rewards))
                break

        # Reduce epsilon (because we need less and less exploration)
        epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)

        # append the episode cumulative reward to the list
        training_rewards.append(cumulative_training_rewards)

    print("Training score over time: " + str(sum(training_rewards) / train_episodes))

    x = range(train_episodes)
    #plt.plot(x, training_rewards)
    #plt.xlabel('episode')
    #plt.ylabel('Training cumulative reward')
    #plt.show()

def test():
    train()
    test_episodes = 100  # Total test episodes
    max_steps = 100  # Max steps per episode

    test_rewards = []

    for episode in range(test_episodes):
        state = env.reset()
        cumulative_test_rewards = 0
        frames = []
        print("****************************************************")
        print("EPISODE ", episode)

        for step in range(max_steps):
            env.render()
            # Take the action (index) that have the maximum expected future reward given that state
            action = np.argmax(Q[state, :])
            new_state, reward, done, info = env.step(action)
            cumulative_test_rewards += reward
            state = new_state

            if done:
                print("Cumulative reward for episode {}: {}".format(episode, cumulative_test_rewards))
                break
        test_rewards.append(cumulative_test_rewards)

    env.close()
    print("Test score over time: " + str(sum(test_rewards) / test_episodes))

def calcLocation(start, end):
    if start == 0:
        return env.encode(0, 0, start, end)
    elif start == 1:
        return env.encode(0, 4, start, end)
    elif start == 2:
        return env.encode(4, 0, start, end)
    else:
        return env.encode(4, 3, start, end)

env = gym.make("Taxi-v3")
#taxi_row, taxi_col, pass_index, dest_index = env.decode(env.reset())
#env.render()
#print(taxi_row, taxi_col, pass_index, dest_index)

action_size = env.action_space.n
state_size = env.observation_space.n
print("Action space size: ", action_size)
print("State space size: ", state_size)


alpha = 0.9  # Learning rate
gamma = 0.9  # Discounting rate
epsilon = 1  # Exploration rate
episodes = 500
Q = np.zeros((state_size, action_size))
f = particleSwarmOptimization(fitnessFunc, (0, 4), 20, 0.25, 5, 1, 5)
trainedRewards = []
for j in range(0, episodes):

    cumulativeReward = 0
    for i in range(0, len(f.swarm)):
        state = env.encode(f.swarm[i].position[0], f.swarm[i].position[1],  f.swarm[i].position[2],  f.swarm[i].position[3])
        print(f.swarm[i].position[0], f.swarm[i].position[1],  f.swarm[i].position[2],  f.swarm[i].position[3])
        #env.reset()
        env.env.s = state
        #env.env.render()
        cumulativeReward += qLearn(env.env.s, alpha, gamma, epsilon, f.swarm[i].position[2], f.swarm[i].position[3])
    f.maximize(2, 25)
    trainedRewards.append(cumulativeReward)

x = range(episodes)
plt.plot(x, trainedRewards)
plt.xlabel('episode')
plt.ylabel('Training cumulative reward')
plt.show()

#for i in range(0, 10):
    #new_state, reward, done, info = env.step(env.action_space.sample())
    #env.env.s = new_state
    #env.env.render()
    #cumulativeReward += reward
    #print('Reward: ', reward)
    #print('Cumulative Reward: ', cumulativeReward)

#test()