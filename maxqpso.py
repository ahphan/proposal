import numpy as np
import gym
import pandas as pd
import math
import copy
import matplotlib.pyplot as plt
from taxiWorld import taxiWorld
#import seaborn
from scipy.signal import savgol_filter
import time


class Agent:
    def __init__(self, env, alpha, gamma):
        self.env = env

        not_pr_acts = 2 + 1 + 1 + 1  # gotoS,D + put + get + root (non primitive actions)
        nA = env.action_space.n + not_pr_acts
        nS = env.observation_space.n
        self.V = np.zeros((nA, nS))
        self.C = np.zeros((nA, nS, nA))
        self.V_copy = self.V.copy()

        s = self.south = 0
        n = self.north = 1
        e = self.east = 2
        w = self.west = 3
        pickup = self.pickup = 4
        dropoff = self.dropoff = 5
        gotoS = self.gotoS = 6
        gotoD = self.gotoD = 7
        get = self.get = 8
        put = self.put = 9
        root = self.root = 10

        self.graph = [
            set(),  # south
            set(),  # north
            set(),  # east
            set(),  # west
            set(),  # pickup
            set(),  # dropoff
            {s, n, e, w},  # gotoSource
            {s, n, e, w},  # gotoDestination
            {pickup, gotoS},  # get -> pickup, gotoSource
            {dropoff, gotoD},  # put -> dropoff, gotoDestination
            {put, get},  # root -> put, get
        ]

        self.alpha = alpha
        self.gamma = gamma
        self.r_sum = 0
        self.new_s = copy.copy(self.env.s)
        self.done = False
        self.num_of_ac = 0


    def is_primitive(self, act):
        if act <= 5:
            return True
        else:
            return False

    def is_terminal(self, a, done):
        RGBY = [(0, 0), (0, self.env.c-1), (self.env.r-1, 0), (self.env.r-1, self.env.c-2)]
        taxirow, taxicol, passidx, destidx = list(self.env.decode(self.env.r, self.env.c, self.env.s))
        taxiloc = (taxirow, taxicol)
        if done:
            return True
        elif a == self.root:
            return done
        elif a == self.put:
            return passidx < 4
        elif a == self.get:
            return passidx >= 4
        elif a == self.gotoD:
            return passidx >= 4 and taxiloc == RGBY[destidx]
        elif a == self.gotoS:
            return passidx < 4 and taxiloc == RGBY[passidx]
        elif self.is_primitive(a):
            # just else
            return True

    def evaluate(self, act, s):
        if self.is_primitive(act):
            return self.V_copy[act, s]
        else: # if composite
            for j in self.graph[act]:
                self.V_copy[j, s] = self.evaluate(j, s)
            Q = np.arange(0)
            for a2 in self.graph[act]:
                Q = np.concatenate((Q, [self.V_copy[a2, s]]))
            max_arg = np.argmax(Q)
            return self.V_copy[max_arg, s]

    # e-Greedy Approach with eps=0.001
    def greed_act(self, act, s):
        e = 0.001
        Q = np.arange(0)
        possible_a = np.arange(0)
        for act2 in self.graph[act]:
            if self.is_primitive(act2) or (not self.is_terminal(act2, self.done)):
                Q = np.concatenate((Q, [self.V[act2, s] + self.C[act, s, act2]]))
                possible_a = np.concatenate((possible_a, [act2]))
        max_arg = np.argmax(Q)
        if np.random.rand(1) < e:
            return np.random.choice(possible_a)
        else:
            return possible_a[max_arg]

    def greedNav(self, act, s,particle):
        e = 0.001
        Q = np.arange(0)
        possible_a = np.arange(0)
        for act2 in self.graph[act]:
            if self.is_primitive(act2) or (not self.is_terminal(act2, self.done)):
                Q = np.concatenate((Q, [self.V[act2, s] + self.C[act, s, act2]]))
                possible_a = np.concatenate((possible_a, [act2]))
        max_arg = np.argmax(Q)
        if np.random.rand(1) < e:
            lswarm = swarmlocal(6, particle)
            return lswarm.lpso(lswarm.particles, particle, act,self.V,self.C)
        else:
            return possible_a[max_arg]

    def MAXQ_0PSO(self, i, s, dsrc, cv2x):  # i is action number
        #self.env.reset()
        RGBY = [(0, 0), (0, self.env.c - 1), (self.env.r - 1, 0), (self.env.r - 1, self.env.c - 2)]
        if self.done:
            i = 11  # to end recursion
        self.done = False
        if self.is_primitive(i):
            #print(i)
            self.new_s, r, self.done, _ = copy.copy(self.env.step(i))
            self.r_sum += r
            self.num_of_ac += 1
            self.V[i, s] = (1 - self.alpha) * self.V[i, s] + self.alpha * r

            return 1
        elif i <= self.root:
            count = 0
            while not self.is_terminal(i, self.done):  # a is new action num
                #env.printOut()
                if i != 6:
                    a = self.greed_act(i, s)
                    N = self.MAXQ_0PSO(a, s, dsrc, cv2x)
                    self.V_copy = self.V.copy()
                    evaluate_res = self.evaluate(i, self.new_s) # observe result state s' - so the value of performing (i, s)
                    self.C[i, s, a] = (1 - self.alpha) * self.C[i, s, a] + self.alpha * self.gamma ** N * evaluate_res
                    #env.printOut()
                    count += N
                    s = self.new_s

                    if count >= maxIter or N >= maxIter:
                        return count

                else:
                    x, y, passPick, passDrop = env.decode(env.r, env.c, s)
                    if i == 6:
                        swarm = Swarm(populationSize, pickUp, dropOff)
                    else:
                        #print()
                        swarm = Swarm(populationSize, pickUp, dropOff)
                        for particle in swarm.particles:
                            x, y, passPick, passDrop = env.decode(env.r, env.c,s)  # decode new state so can update position
                            particle.pos = (x, y)  # update position coordinates
                            particle.encodedPos = s  # update encoded position

                    completedSwarm = []
                    numPart = 0
                    while len(swarm.particles) != 0:
                        for particle in swarm.particles:
                            numPart = numPart + 1
                            #taxi.reset()
                            #env.reset()
                            env.s = particle.encodedPos
                            s = particle.encodedPos
                            #print("PARTICLE ",numPart)
                            #env.printOut()
                            #x, y, passPick, passDrop = env.decode(env.r, env.c, s)

                            a = self.greedNav(i, s,particle)
                            N = self.MAXQ_0PSO(a, s, dsrc, cv2x)
                            self.V_copy = self.V.copy()
                            evaluate_res = self.evaluate(i, self.new_s)  # observe result state s' - so the value of performing (i, s)
                            self.C[i, s, a] = (1 - self.alpha) * self.C[i, s, a] + self.alpha * self.gamma ** N * evaluate_res
                            count += N
                            s = self.new_s
                            #env.printOut()

                            x, y, passPick, passDrop = env.decode(env.r, env.c,s)  # decode new state so can update position
                            particle.pos = (x, y)  # update position coordinates
                            particle.encodedPos = s  # update encoded position

                            if i == 6 and particle.pos == RGBY[pickUp]:
                                swarm.bestScePos = particle.pos
                                if particle.num == 1:
                                    completedSwarm.append(swarm.particles.pop(0))
                                    for k in range(0, len(swarm.particles)):
                                        swarm.particles.pop(0)
                                else:
                                    completedSwarm.append(swarm.particles.pop(0))
                                    for otherParticle in swarm.particles:
                                        if dsrc:
                                            xdiff = (swarm.bestScePos[0] - otherParticle.pos[0]) ^ 2
                                            ydiff = (swarm.bestScePos[1] - otherParticle.pos[1]) ^ 2
                                            dist = math.sqrt(abs(xdiff + ydiff))

                                            if dist <= dsrcDist:
                                                particleSwarmOptimization(otherParticle, swarm.bestScePos)
                                        elif cv2x:
                                            xdiff = (swarm.bestScePos[0] - otherParticle.pos[0]) ^ 2
                                            ydiff = (swarm.bestScePos[1] - otherParticle.pos[1]) ^ 2
                                            dist = math.sqrt(abs(xdiff + ydiff))

                                            if dist <= cv2xDist:
                                                particleSwarmOptimization(otherParticle, swarm.bestScePos)
                                        else:
                                            particleSwarmOptimization(otherParticle, swarm.bestScePos)

                            if count >= maxIter or N >= maxIter:
                                return count
                        numPart = 0
            return count

    def MAXQ_0(self, i, s):  # i is action number
        if self.done:
            i = 11  # to end recursion
        self.done = False
        if self.is_primitive(i):
            self.new_s, r, self.done, _ = copy.copy(self.env.step(i))
            # env.render()
            self.r_sum += r
            self.num_of_ac += 1
            self.V[i, s] = (1 - self.alpha) * self.V[i, s] + self.alpha * r
            return 1
        elif i <= self.root:
            count = 0

            while not self.is_terminal(i, self.done):  # a is new action num
                a = self.greed_act(i, s)
                N = self.MAXQ_0(a, s)
                self.V_copy = self.V.copy()
                evaluate_res = self.evaluate(i,self.new_s)  # observe result state s' - so the value of performing (i, s)
                self.C[i, s, a] = (1 - self.alpha) * self.C[i, s, a] + self.alpha * self.gamma ** N * evaluate_res
                count += N
                s = self.new_s

                if count >= maxIter or N >= maxIter:
                    return count

            return count

    def reset(self):
        self.env.reset()
        self.r_sum = 0
        self.num_of_ac = 0
        self.done = False
        self.new_s = copy.copy(self.env.s)



# PSO PARAMETERS
width = 10
height = 10
populationSize = 5
lowB = 0 #lower boundary of search space
highB = height-1 #upper boundary of search space
dsrcDist = 300/500 #meters
cv2xDist = 390/500 #meters (30% more than dsrc)
personalFactor = 0.1
socialFactor = 0.6
maxIter = 5000
#populationSize = 30
vMax = 5
inertiaW = 0.5

# TRAINING PHASE
training_rewards = []  # list of rewards

class Particle():
    def __init__(self, x, y, encoded, velocity, num):
        self.pos = [x, y]
        self.encodedPos = encoded
        self.velocity = velocity
        self.bestPos = self.pos.copy()
        self.bestEncodedPos = self.encodedPos
        self.bestReward = -1
        self.cumulativeReward = 0
        self.num = num

def psolocal(mainPart,particle):
    r1 = np.random.uniform(0, 3)

    personalCo = personalFactor * r1 * math.sqrt(abs((mainPart.pos[0] - particle.pos[0]) + (mainPart.pos[1] - particle.pos[1])))
    newVelocity = inertiaW * particle.velocity + personalCo

    if newVelocity > vMax:
        particle.velocity = np.random.randint(0, 6)
    elif newVelocity < 0:
        particle.velocity = np.random.randint(0, 6)
    else:
        particle.velocity = round(newVelocity)

    return particle.velocity

class swarmlocal():
    def __init__(self, element,mainPart):
        self.particles = [] #List of particles in the swarm
        self.bestPos = None #Best particle of the swarm
        self.bestReward = -1 #maybe set to none?
        mainX, mainY, pickUp, dropOff = env.decode(env.r, env.c, mainPart.encodedPos)

        for i in range(element):
            x = round(np.random.randint(-2, 2))
            while mainX+x < lowB or mainX+x > highB:
                x = round(np.random.randint(-2, 2))
            y = round(np.random.randint(-2, 2))
            while mainY+y < lowB or mainY+y > highB:
                y = round(np.random.randint(-2, 2))
            encodedPos = env.encode(env.r, env.c, mainX+x, mainY+y, pickUp, dropOff)
            velocity = round(np.random.randint(0, 6)) # pick an action
            particle = Particle(mainX+x, mainY+y, encodedPos, velocity,i)
            env.s = particle.encodedPos

            self.particles.append(particle)

    def lpso(self,particles,mainPart,act,V,C):
        Qvals = []
        for lpar in particles:
            env.s = lpar.encodedPos
            s = env.s
            new_state, reward, done, info = env.step(lpar.velocity)

            # Update the Q table using the Bellman equation: Q(s,a):= Q(s,a) + lr [R(s,a) + gamma * max Q(s',a') - Q(s,a)]
            Q = V[lpar.velocity, s] + C[act, s, lpar.velocity]
            #cumulative_training_rewards += reward  # increment the cumulative reward
            Qvals.append(Q)
            s = new_state  # Update the state

            # UPDATE PARTICLE
            x, y, passPick, passDrop = env.decode(env.r, env.c,new_state)  # decode new state so can update position
            lpar.pos = [x, y]  # update position coordinates
            lpar.encodedPos = new_state  # update encoded position
            lpar.cumulativeReward += reward

        maxi = Qvals.index(np.max(Qvals))
        part = self.particles[maxi]
            #env.s = lpar.encodedPos
        return psolocal(mainPart, part)

class Swarm():
    def __init__(self, element,pickUp,dropOff):
        self.particles = [] #List of particles in the swarm
        self.bestScePos = None #Best particle of the swarm
        self.bestDesPos = None
        self.bestReward = -1 #maybe set to none?

        for i in range(element):
            x = round(np.random.randint(lowB, highB+1))
            y = round(np.random.randint(lowB, highB+1))
            encodedPos = env.encode(env.r, env.c, x, y, pickUp, dropOff)
            velocity = round(np.random.randint(0, 6)) # pick an action
            particle = Particle(x, y, encodedPos, velocity, i)
            self.particles.append(particle)

            self.bestDesPos = particle.pos.copy()
            self.bestScePos = particle.pos.copy()



def particleSwarmOptimization(particle,bestPos):
    r1 = np.random.uniform(0, 3)
    r2 = np.random.uniform(0, 3)

    personalCo = personalFactor * r1 * math.sqrt(abs((particle.bestPos[0] - particle.pos[0]) + (particle.bestPos[1] - particle.pos[1])))
    socialCo = socialFactor * r2 * math.sqrt(abs((bestPos[0] - particle.pos[0]) + (bestPos[1] - particle.pos[1])))
    newVelocity = inertiaW * particle.velocity + personalCo + socialCo

    if newVelocity > 3:
        particle.velocity = np.random.randint(0, 3)
    elif newVelocity < 0:
        particle.velocity = np.random.randint(0, 3)
    else:
        particle.velocity = round(newVelocity)

    nextState, reward, done, info = env.step(particle.velocity)  # perform action
    x, y, passPick, passDrop = env.decode(env.r, env.c, nextState)  # decode new state so can update position
    particle.pos = (x, y)  # update position
    particle.encodedPos = nextState

    env.s = particle.encodedPos

alpha = 0.1
gamma = 0.9
env = taxiWorld(width,height)
#env = gym.make('Taxi-v3').env
taxi = Agent(env, alpha, gamma)
episodes = 5001
totalList = []
for k in range(1,12,3):
    populationSize = k
    sum_list = []

    for j in range(episodes):
        taxi.reset()
        #taxi.r_sum = 0
        pickUp = round(np.random.randint(0, 4))
        dropOff = round(np.random.randint(0, 4))
        while dropOff == pickUp:
            dropOff = round(np.random.randint(0, 4))

        taxi.MAXQ_0PSO(10, env.s,0,0)  # start in root
        sum_list.append(taxi.r_sum / populationSize)


        if (j % 1000 == 0):
            print('already made', j, 'episodes')
    totalList.append(sum(sum_list)/episodes)
    #print('already made', j, 'episodes')

# env = taxiWorld(width,height)
# #env = gym.make('Taxi-v3').env
# taxi = Agent(env, alpha, gamma)
# r_list = []
#
# for j in range(episodes):
#     taxi.reset()
#
#     pickUp = round(np.random.randint(0, 4))
#     dropOff = round(np.random.randint(0, 4))
#     while dropOff == pickUp:
#         dropOff = round(np.random.randint(0, 4))
#
#     taxi.MAXQ_0PSO(10, env.s,0,1)  # start in root
#     r_list.append(taxi.r_sum / populationSize)
#
#     if (j % 1000 == 0):
#         print('already made', j, 'episodes')

env = taxiWorld(width,height)
#env = gym.make('Taxi-v3').env
taxi = Agent(env, alpha, gamma)
tot_list = []


# for j in range(episodes):
#     taxi.reset()
#     populationSize = 1
#     # taxi.r_sum = 0
#     pickUp = round(np.random.randint(0, 4))
#     dropOff = round(np.random.randint(0, 4))
#     while dropOff == pickUp:
#         dropOff = round(np.random.randint(0, 4))
#
#     taxi.MAXQ_0(10, env.s)  # start in root
#     tot_list.append(taxi.r_sum / populationSize)
#
#     if (j % 1000 == 0):
#         print('already made', j, 'episodes')


def calcAvg(rewards):
    avgR = []
    j = 0
    while j <= len(rewards)+1:
        avgR.append(np.mean(rewards[j:j + 20]))
        j = j + 20


    return avgR
#sns.set(style='darkgrid')
#sns.set(font_scale=1.5)

# df = pd.DataFrame(calcAvg(tot_list))
# df.to_csv(r'results/maxq-10x10.csv')
# dp = pd.DataFrame(calcAvg(sum_list))
# dp.to_csv(r'results/maxpso-10x10.csv')

#plt.figure(figsize=(15, 7.5))

#plt.plot(tot_list,'b')
#plt.plot(sum_list,'r')
#plt.plot(r_list,'g')

# plt.xlabel('episode num')
# plt.ylabel('points')
# plt.show()
print(totalList)
# mTot_list = []
# j = 0
# while j < episodes:
#     mTot_list.append(statistics.mean(tot_list[j:j+100]))
#     j = j + 1001


