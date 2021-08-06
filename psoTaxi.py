import gym
from gym import envs
import numpy as np
import time
import pandas as pd
import math
from taxiWorld import taxiWorld


# Things to add: Maybe add a new reward for picking up the person and dropping off?
# Add in average cumulative reward?

# Actions
# Blue: Pick up location
# Purple: Drop off location
# 0: Going down (south)
# 1: Going up (north)
# 2: Going right (east)
# 3: Going left (west)
# 4: picking up
# 5: dropping off


personalFactor = 2.0
socialFactor = 2.0
maxIter = 10000
populationSize = 5
vMax = 5


#set up pick up and drop off location
pickUp = round(np.random.randint(0, 4))
dropOff = round(np.random.randint(0, 4))
while dropOff == pickUp:
    dropOff = round(np.random.randint(0, 4))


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
    def __init__(self, element):
        self.particles = [] #List of particles in the swarm
        self.bestPos = None #Best particle of the swarm
        self.bestReward = -1 #maybe set to none?

        for i in range(element):
            x = round(np.random.randint(lowB, highB+1))
            y = round(np.random.randint(lowB, highB+1))
            encodedPos = env.encode(env.r,env.c,x, y, pickUp, dropOff)
            velocity = round(np.random.randint(0, 6)) # pick an action
            particle = Particle(x, y, encodedPos, velocity)
            self.particles.append(particle)
            if self.bestPos != None:
                self.bestPos = particle.pos.copy()
            else:
                self.bestPos = particle.pos.copy()

def particleSwarmOptimization():
    env = taxiWorld(width, height)
    inertiaW = np.random.uniform(2.45, 2.6)
    #inertiaW = 2.51
    #print(inertiaW)
    trainingRewards=[]
    swarm = Swarm(populationSize)
    completedSwarm = []
    currIter = 0
    while currIter < maxIter and (len(swarm.particles) != 0):
        count = 0
        for particle in swarm.particles:
            env.reset()
            env.s = particle.encodedPos
            #print("PARTICLE ", count + 1)
            #env.render()

            #r1 = np.random.uniform(0, 1.16)
            #r2 = np.random.uniform(0, 1.16)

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

            nextState, reward, done, info = env.step(particle.velocity) #perform action
            x, y, passPick, passDrop = env.decode(env.r,env.c,nextState) # decode new state so can update position
            particle.pos = [x, y] # update position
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

            # If the swarm has successfully dropped off, then remove from swarm
            if done:
                particle.completed = currIter
                completedSwarm.append(swarm.particles.pop(count))

                #print(len(swarm.particles))

            count += 1

        currIter += 1
        #print(currIter)
        totalSum = 0
        for part in swarm.particles:
            totalSum = totalSum + part.cumulativeReward
        trainingRewards.append(totalSum/populationSize)
    if (currIter == maxIter):
        print("Max number of epsiodes reached")
        print("Particles left: ", len(swarm.particles))
    else:
        print("All Particles were dropped off!")
        print("Total episodes: ", currIter)
    total = 0
    for item in completedSwarm:
        total += item.cumulativeReward/item.completed

    print("Average Reward: ", total/currIter)
    return trainingRewards

width = 5
height = 5
env = taxiWorld(width,height)
lowB = 0 #lower boundary of search space
highB = width-1 #upper boundary of search space
print("Pick up: ", pickUp)
print("Drop off: ", dropOff)
trainingRewards = particleSwarmOptimization()


df = pd.DataFrame(trainingRewards)
df.to_csv(r'results/pso-5x5.csv')
# {action: [(probability, nextstate, reward, done}]}
# Taxi position at (4,2) and passenger's index= 3 and drop=off location= 2

#print("State:", state)
#env.s = state
#env.render()
