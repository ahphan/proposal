import numpy as np
import random
import matplotlib.pyplot as plt
import gym
import math
from taxiWorld import taxiWorld

#env = gym.make("Taxi-v3").env
env = taxiWorld(5,5)
action_size = env.action_space.n
state_size = env.observation_space.n

# INITIALISE Q TABLE TO ZERO
Q = np.zeros((state_size, action_size))

lowB = 0 #lower boundary of search space
highB = 4 #upper boundary of search space
personalFactor = 2.0
socialFactor = 2.0
maxIter = 10000
#populationSize = 30
vMax = 5
inertiaW = np.random.uniform(2.45, 2.6)

alpha = 0.1  # Learning rate
gamma = 0.9  # Discounting rate
#epsilon = 1  # Exploration rate
max_epsilon = 1  # Exploration probability at start
min_epsilon = 0.01  # Minimum exploration probability
decay_rate = 0.01  # Exponential decay rate for exploration prob
class Particle():
    def __init__(self, x, y, encoded, velocity):
        self.pos = [x, y]
        self.encodedPos = encoded
        self.velocity = velocity
        self.bestPos = self.pos.copy()
        self.bestEncodedPos = self.encodedPos
        self.bestReward = -1
        self.cumulativeReward = 0
        self.completed = 0

class Swarm():
    def __init__(self, element,pickUp,dropOff):
        self.particles = [] #List of particles in the swarm
        self.bestPos = None #Best particle of the swarm
        self.bestReward = -1 #maybe set to none?

        for i in range(element):
            x = round(np.random.randint(lowB, highB+1))
            y = round(np.random.randint(lowB, highB+1))
            encodedPos = env.encode(env.r, env.c, x, y, pickUp, dropOff)
            velocity = round(np.random.randint(0, 6)) # pick an action
            particle = Particle(x, y, encodedPos, velocity)
            self.particles.append(particle)
            if self.bestPos != None:
                self.bestPos = particle.pos.copy()
            else:
                self.bestPos = particle.pos.copy()

def particleSwarmOptimization(particle,swarm):
    r1 = np.random.uniform(0, 3)
    r2 = np.random.uniform(0, 3)

    personalCo = personalFactor * r1 * math.sqrt(abs((particle.bestPos[0] - particle.pos[0]) + (particle.bestPos[1] - particle.pos[1])))
    socialCo = socialFactor * r2 * math.sqrt(abs((swarm.bestPos[0] - particle.pos[0]) + (swarm.bestPos[1] - particle.pos[1])))
    newVelocity = inertiaW * particle.velocity + personalCo + socialCo

    if newVelocity > vMax:
        particle.velocity = np.random.randint(0, 6)
    elif newVelocity < 0:
        particle.velocity = np.random.randint(0, 6)
    else:
        particle.velocity = round(newVelocity)

    nextState, reward, done, info = env.step(particle.velocity)  # perform action
    x, y, passPick, passDrop = env.decode(env.r, env.c, nextState)  # decode new state so can update position
    particle.pos = [x, y]  # update position
    particle.encodedPos = nextState

    env.s = particle.encodedPos
    #env.render()

    # check if personal best reward
    if particle.bestReward < reward:
        particle.bestPos = particle.pos.copy()
        particle.bestEncodedPos = particle.encodedPos
        particle.bestReward = reward

        # check if global best reward
        if swarm.bestReward < reward:
            swarm.bestPos = particle.pos.copy()
        swarm.bestEncodedPos = particle.encodedPos
        swarm.bestReward = reward

        particle.cumulativeReward += reward


def QPSO(populationSize):
    train_episodes = 500
    max_steps = 1000
    currIter = 1
    trainingRewards = []
    epsilon = 1

    for episode in range(train_episodes):
        pickUp = round(np.random.randint(0, 4))
        dropOff = round(np.random.randint(0, 4))
        while dropOff == pickUp:
            dropOff = round(np.random.randint(0, 4))

        #print("Pick up: ", pickUp)
        #print("Drop off: ", dropOff)

        swarm = Swarm(populationSize, pickUp, dropOff)
        completedSwarm = []
        env.s = swarm.particles[0].encodedPos
       # env.printOut()


        cumulativeReward = 0
        step = 1
        #while step < max_steps and len(swarm.particles) != 0:
        for step in range(max_steps):
            env.reset()
            count = 0

            for particle in swarm.particles:

                env.s = particle.encodedPos
                #print("Particle ", count+1)
                #env.printOut()

                exp_exp_tradeoff = random.uniform(0, 1)  # choose a random number

                # If this number > epsilon, select the action corresponding to the biggest Q value for this state (Exploitation)
                if exp_exp_tradeoff > epsilon:
                    action = np.argmax(Q[env.s, :])
                    # Else choose a random action (Exploration)
                else:
                    action = env.action_space.sample()

                particle.velocity = action
                nextState, reward, done, info = env.step(particle.velocity)


                Q[env.s, action] = Q[env.s, action] + alpha * (reward + gamma * np.max(Q[nextState, :]) - Q[env.s, action])
                cumulativeReward += reward
                x, y, passPick, passDrop = env.decode(env.r, env.c, nextState)  # decode new state so can update position
                particle.pos = [x, y]  # update position coordinates
                particle.encodedPos = nextState  # update encoded position
                particle.cumulativeReward += reward

                env.s = particle.encodedPos
                #env.printOut()

                if done:
                    break

                    particle.completed = currIter  # Set number of epsiodes it took to complete

                    if swarm.bestReward < reward:
                        swarm.bestPos = particle.pos.copy()
                        swarm.bestEncodedPos = particle.encodedPos
                        swarm.bestReward = reward

                    completedSwarm.append(swarm.particles.pop(count))  # Remove it from the swarm

                    # Set count back by one
                    for otherParticle in swarm.particles:  # For each particle, perform PSO for one step
                        particleSwarmOptimization(otherParticle, swarm)

                step += 1
                count += 1
            if done:
                break
        epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
        currIter += 1
        trainingRewards.append(cumulativeReward)


    if (currIter == maxIter):
        print("Max number of epsiodes reached")
        print("Particles left: ", len(swarm.particles))
    else:
        print("All Particles were dropped off!")
        print("Total episodes: ", currIter)

    total = 0
    for item in completedSwarm:
        total += item.cumulativeReward/item.completed
    print("Average Reward: ", sum(trainingRewards)/(currIter))
    x = range(currIter-1)

    plt.plot(trainingRewards)
    plt.xlabel('episode')
    plt.ylabel('Training cumulative reward')
    plt.show()

 # set up pick up and drop off location


QPSO(1)

#state = env.reset()
#env.printOut()
#done = False
#total_reward = 0
#while(done == False):
    #action = np.argmax(Q[state,:]) # Choose best action (Q-table)
    #state, reward, done, info = env.step(action) # Take action
    #env.printOut()
    #total_reward += reward
#total = []
#for i in range(0,10):
#    total.append(QPSO(15))

#avg_reward = 0
#avg_episodes =0
#for i in range(0, len(total)):
#    avg_reward += total[i][0]
#    avg_episodes += total[i][1]
#print('------------------------------')
#print("Average reward: ", avg_reward/10)
#print("Average episodes: ", avg_episodes/10)