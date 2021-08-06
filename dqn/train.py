"""
Training loop

This module trains the DQN agent by trial and error. In this module the DQN
agent will play the game episode by episode, store the gameplay experiences
and then use the saved gameplay experiences to train the underlying model.
"""
import gym
from dqn_agent import DqnAgent
from replay_buffer import ReplayBuffer
import matplotlib.pyplot as plt
import numpy as np

def evaluate_training_result(env, agent):
    """
    Evaluates the performance of the current DQN agent by using it to play a
    few episodes of the game and then calculates the average reward it gets.
    The higher the average reward is the better the DQN agent performs.

    :param env: the game environment
    :param agent: the DQN agent
    :return: average reward across episodes
    """
    total_reward = 0.0
    episodes_to_play = 10
    for i in range(episodes_to_play):
        state = env.reset()
        done = False
        episode_reward = 0.0
        while not done:
            action = agent.policy(state)
            next_state, reward, done, _ = env.step(action)
            episode_reward += reward
            state = next_state
        total_reward += episode_reward
    average_reward = total_reward / episodes_to_play
    return average_reward


def collect_gameplay_experiences(env, agent, buffer,pso):
    """
    Collects gameplay experiences by playing env with the instructions
    produced by agent and stores the gameplay experiences in buffer.

    :param env: the game environment
    :param agent: the DQN agent
    :param buffer: the replay buffer
    :return: None
    """

    if isinstance(pso,int):
        state = env.reset()
    else:
        env.reset()
        state = pso
        env.env.state = state
    done = False
    totReward = 0

    while not done:
        action = agent.collect_policy(state) # action 0 -> left, action 1 -> right
        next_state, reward, done, _ = env.step(action)
        #env.render()
        totReward += reward
        if done:
            reward = -1
            buffer.store_gameplay_experience(state, next_state,
                                             reward, action, done)
            return totReward
        buffer.store_gameplay_experience(state, next_state,
                                         reward, action, done)
        state = next_state


class ParticleSwarmOptimisation(object):

    def __init__(self, fitnessFunction, bounds, numParticles, omega, v, phiL, phiG,env):
        self.bestGlobalFitness = -np.inf
        self.bestGlobalPos = []
        self.fitnessFunction = fitnessFunction
        self.bounds = bounds
        self.swarm = []  # Create swarm
        for i in range(numParticles):
            self.swarm.append(Particle(bounds, omega, v, phiL, phiG,env))

    def maxamise(self, maxIterations, target,env,agent, buffer):
        bestGlobalFitness = -np.inf
        bestGlobalPos = []
        # Optimisation loop
        for i in range(1, maxIterations):
            # Evaluate each particles fitness
            for p in self.swarm:
                fitness = p.evaluate(self.fitnessFunction,env,agent,buffer)
                # Determine if current particle is new global best
                if fitness > bestGlobalFitness:
                    bestGlobalPos = p.bestPos.copy()
                    bestGlobalFitness = p.bestFitness
            # Update velocity and positions
            for p in self.swarm:
                p.updateVelocity(bestGlobalPos)
                p.updatePosition(self.bounds)
                # Resample best to see if environment is solved
            bestGlobalFitness = self.fitnessFunction(env,agent,buffer,bestGlobalPos)
            print('Iteration: ' + str(i) + ' Global best: ' + str(bestGlobalFitness))
            if bestGlobalFitness > target:
                return i
        return i  # failed to solve


class Particle:
    def __init__(self, bounds, omega, v, phiL, phiG,env):
        self.bestFitness = -np.inf
        self.bestPos = []
        self.omega, self.phiL, self.phiG = omega, phiL, phiG

        #self.position = np.random.uniform(low=-0.05, high=0.05, size=4)
        self.position = env.reset()
        self.velocity = np.random.uniform(low=-v, high=v, size=4)

    # evaluate current fitness
    def evaluate(self, fitnessFunction,env,agent,buffer):
        fitness = fitnessFunction(env,agent,buffer,self.position)
        # update best position
        if fitness > self.bestFitness:
            self.bestPos = self.position.copy()
            self.bestFitness = fitness
        else:
            # Re-evaluate best
            self.bestFitness = fitnessFunction(env,agent,buffer,self.bestPos)
        return self.bestFitness

    # update new particle velocity
    def updateVelocity(self, globalBest):
        velLocal = self.phiL * np.random.rand((len(self.bestPos))) * (self.bestPos - self.position)
        velGlobal = self.phiG * np.random.rand((len(self.bestPos))) * (globalBest - self.position)
        self.velocity = self.omega * self.velocity + velLocal + velGlobal

    # update the particle position
    def updatePosition(self, bounds):
        self.position = self.position + self.velocity
        self.position[self.position < bounds[0]] = bounds[0]
        self.position[self.position > bounds[1]] = bounds[1]


def train_model(max_episodes=1000):
    """
    Trains a DQN agent to play the CartPole game by trial and error

    :return: None
    """
    agent = DqnAgent()
    buffer = ReplayBuffer()
    env = gym.make('CartPole-v0')
    avgReward = []
    # for _ in range(100):
    #     collect_gameplay_experiences(env, agent, buffer,0)

    weightSpaceBounds = 8
    numberOfParticles = 15
    momentum = 0.5
    initialVelocityBounds = 0.25
    localWeight = 2
    globalWeight = 2

    p = [weightSpaceBounds, numberOfParticles, momentum, initialVelocityBounds, localWeight, globalWeight]

    for i in range(1, 5):
        solver = ParticleSwarmOptimisation(collect_gameplay_experiences, (-p[0], p[0]), p[1], p[2], p[3], p[4], p[5],env)
        k = solver.maxamise(10, 195, env, agent, buffer)
        print('Trail ' + str(i) + ' solved in ' + str(k) + ' iterations')

    for episode_cnt in range(max_episodes):
        collect_gameplay_experiences(env, agent, buffer,0)
        gameplay_experience_batch = buffer.sample_gameplay_batch()
        loss = agent.train(gameplay_experience_batch)
        avg_reward = evaluate_training_result(env, agent)
        print('Episode {0}/{1} and so far the performance is {2} and '
              'loss is {3}'.format(episode_cnt, max_episodes,
                                   avg_reward, loss[0]))
        avgReward.append(avg_reward)
        if episode_cnt % 20 == 0:
            agent.update_target_network()
    env.close()
    print('No bug lol!!!')
    plt.plot(avgReward)
    plt.xlabel('episode num')
    plt.ylabel('points')
    plt.show()

train_model()
