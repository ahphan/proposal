import numpy as np
import gym
import math
import copy
#import matplotlib.pyplot as plt
from taxiWorld import taxiWorld
#import seaborn as sns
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

    def MAXQ_0(self, i, s):  # i is action number
        #self.env.reset()
        if self.done:
            i = 11  # to end recursion
            particle.completed = 1
        self.done = False
        if self.is_primitive(i):
            self.new_s, r, self.done, _ = copy.copy(self.env.step(i))
            #self.env.printOut()
            self.r_sum += r
            self.num_of_ac += 1
            self.V[i, s] = (1 - self.alpha) * self.V[i, s] + self.alpha * r

            particle.cumulativeReward += r

            if r > particle.bestReward:
                particle.bestReward = r

            return 1
        elif i <= self.root:
            count = 0

            while not self.is_terminal(i, self.done):  # a is new action num
                if i > 7:
                    a = self.greed_act(i, s)
                else:
                    r1 = np.random.uniform(0, 3.5)
                    r2 = np.random.uniform(0, 1)

                    personalCo = personalFactor * r1 * math.sqrt(abs((particle.bestPos[0] - particle.pos[0]) + (particle.bestPos[1] - particle.pos[1])))
                    socialCo = socialFactor * r2 * math.sqrt(abs((swarm.bestPos[0] - particle.pos[0]) + (swarm.bestPos[1] - particle.pos[1])))
                    a = round(inertiaW * particle.velocity + personalCo + socialCo)
                    particle.velocity = a

                N = self.MAXQ_0(a, s)
                self.V_copy = self.V.copy()
                evaluate_res = self.evaluate(i, self.new_s) # observe result state s' - so the value of performing (i, s)
                self.C[i, s, a] = (1 - self.alpha) * self.C[i, s, a] + self.alpha * self.gamma ** N * evaluate_res
                count += N
                s = self.new_s
                env.printOut()

                x, y, passPick, passDrop = env.decode(env.r, env.c,s)  # decode new state so can update position
                particle.pos = [x, y]  # update position coordinates
                particle.encodedPos = s  # update encoded position

                if swarm.bestReward < self.C[i, s, a]:
                    swarm.bestReward = self.C[i, s, a]

            return count

    def reset(self):
        self.env.reset()
        self.r_sum = 0
        self.num_of_ac = 0
        self.done = False
        self.new_s = copy.copy(self.env.s)



# PSO PARAMETERS
lowB = 0 #lower boundary of search space
highB = 4 #upper boundary of search space
personalFactor = 0.6
socialFactor = 0.5
maxIter = 10000
#populationSize = 30
vMax = 5
inertiaW = -0.1

# TRAINING PHASE
training_rewards = []  # list of rewards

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

alpha = 0.1
gamma = 0.9
env = taxiWorld(5,5)
#env = gym.make('Taxi-v3').env
taxi = Agent(env, alpha, gamma)
episodes = 5000
sum_list = []
populationSize = 5

for j in range(episodes):
    taxi.reset()
    #env.render()
    pickUp = round(np.random.randint(0, 4))
    dropOff = round(np.random.randint(0, 4))
    while dropOff == pickUp:
        dropOff = round(np.random.randint(0, 4))

    swarm = Swarm(populationSize, pickUp, dropOff)
    completedSwarm = []
    while len(swarm.particles) != 0:
        count = 0
        for particle in swarm.particles:
        #taxi.MAXQ_0(10, env.s)  # start in root
            env.reset()
            print("Particle: ",count)
            env.s = particle.encodedPos
            env.printOut()
            taxi.MAXQ_0(10, particle.encodedPos)  # start in root
            env.printOut()
            count += 1

            #if (particle.completed == 1):
            #    if swarm.bestReward < particle.bestReward:
            #        swarm.bestPos = particle.pos.copy()
            #        swarm.bestEncodedPos = particle.encodedPos
            #        swarm.bestReward = particle.cumulativeReward
            #    completedSwarm.append(swarm.particles.pop(count))
            #    sum_list.append(taxi.r_sum/populationSize)

            #    for otherParticle in swarm.particles:  # For each particle, perform PSO for one step
            #        particleSwarmOptimization(otherParticle, swarm)



    if (j % 1000 == 0):
        print('already made', j, 'episodes')
    #print('already made', j, 'episodes')

with open('listfile.txt', 'w') as filehandle:
    for listitem in sum_list:
        filehandle.write('%s\n' % listitem)

#sns.set(style='darkgrid')
#sns.set(font_scale=1.5)
#plt.figure(figsize=(15, 7.5))
#plt.plot(sum_list)
#plt.xlabel('episode num')
#plt.ylabel('points')
#plt.show()