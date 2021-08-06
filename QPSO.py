import numpy as np
import math
import matplotlib.pyplot as plt
import gym
import random
#from IPython.display import clear_output
from time import sleep
from taxiWorld import taxiWorld

# CREATE THE ENVIRONMENT
#env = gym.make("Taxi-v3")
width = 25
height = 25
env = taxiWorld(width,height)
action_size = env.action_space.n
state_size = env.observation_space.n
print("Action space size: ", action_size)
print("State space size: ", state_size)



# HYPERPARAMETERS
train_episodes = 5000 # Total train episodes
test_episodes = 100  # Total test episodes
max_steps = 1000  # Max steps per episode
alpha = 0.1  # Learning rate
gamma = 0.9  # Discounting rate

# EXPLORATION / EXPLOITATION PARAMETERS
epsilon = 1  # Exploration rate
max_epsilon = 1  # Exploration probability at start
min_epsilon = 0.01  # Minimum exploration probability
decay_rate = 0.01  # Exponential decay rate for exploration prob

# PSO PARAMETERS
lowB = 0 #lower boundary of search space
highB = height-1 #upper boundary of search space
personalFactor = 2.0
socialFactor = 2.0
maxIter = 10000
#populationSize = 30
vMax = 5
inertiaW = np.random.uniform(2.45, 2.6)
dsrcDist = 300/500 #meters
cv2xDist = 390/500 #meters (30% more than dsrc)
populationSize = 25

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
            particle = Particle(mainX+x, mainY+y, encodedPos, velocity)
            env.s = particle.encodedPos

            self.particles.append(particle)

    def lpso(self,particles,mainPart,Q):
        Qvals = []
        for lpar in particles:
            env.s = lpar.encodedPos
            state = env.s
            new_state, reward, done, info = env.step(lpar.velocity)

            # Update the Q table using the Bellman equation: Q(s,a):= Q(s,a) + lr [R(s,a) + gamma * max Q(s',a') - Q(s,a)]
            Q[state, lpar.velocity] = Q[state, lpar.velocity] + alpha * (reward + gamma * np.max(Q[new_state, :]) - Q[state, lpar.velocity])
            #cumulative_training_rewards += reward  # increment the cumulative reward
            Qvals.append(Q[state, lpar.velocity])
            state = new_state  # Update the state

            # UPDATE PARTICLE
            x, y, passPick, passDrop = env.decode(env.r, env.c,new_state)  # decode new state so can update position
            lpar.pos = [x, y]  # update position coordinates
            lpar.encodedPos = new_state  # update encoded position
            lpar.cumulativeReward += reward

        maxi = Qvals.index(np.max(Qvals))
        part = self.particles[maxi]
            #env.s = lpar.encodedPos
        return psolocal(mainPart, part)




def QPSO(populationSize,dsrc,cv2x,ls,opt):
    epsilon = 1
    training_rewards = []
    # INITIALISE Q TABLE TO ZERO
    Q = np.zeros((state_size, action_size))

    for episode in range(train_episodes):
        env.reset()  # Reset the environment
        cumulative_training_rewards = 0

        pickUp = round(np.random.randint(0, 4))
        dropOff = round(np.random.randint(0, 4))
        while dropOff == pickUp:
            dropOff = round(np.random.randint(0, 4))

        swarm = Swarm(populationSize, pickUp, dropOff)
        completedSwarm = []

        for step in range(max_steps):
            env.reset()
            count = 0

            for particle in swarm.particles:
                # Choose an action (a) among the possible states (s)
                exp_exp_tradeoff = random.uniform(0, 1)  # choose a random number
                env.s = particle.encodedPos
                state = env.s
                # If this number > epsilon, select the action corresponding to the biggest Q value for this state (Exploitation)
                if exp_exp_tradeoff > epsilon:
                    action = np.argmax(Q[state, :])
                    # Else choose a random action (Exploration)
                else:
                    #env.printOut()
                    if ls:
                        lswarm = swarmlocal(6, particle)
                        action = lswarm.lpso(lswarm.particles,particle,Q)
                        env.s = particle.encodedPos
                        state = env.s
                    else:
                        action = env.action_space.sample()

                # Perform the action (a) and observe the outcome state(s') and reward (r)
                new_state, reward, done, info = env.step(action)

                # Update the Q table using the Bellman equation: Q(s,a):= Q(s,a) + lr [R(s,a) + gamma * max Q(s',a') - Q(s,a)]
                Q[state, action] = Q[state, action] + alpha * (
                            reward + gamma * np.max(Q[new_state, :]) - Q[state, action])
                cumulative_training_rewards += reward  # increment the cumulative reward
                state = new_state  # Update the state
                #env.printOut()
                # UPDATE PARTICLE
                x, y, passPick, passDrop = env.decode(env.r, env.c,
                                                      new_state)  # decode new state so can update position
                particle.pos = [x, y]  # update position coordinates
                particle.encodedPos = new_state  # update encoded position
                particle.cumulativeReward += reward

                env.s = particle.encodedPos

                # If we reach the end of the episode
                if done:
                    #print("Cumulative reward for episode {}: {}".format(episode, cumulative_training_rewards))

                    if swarm.bestReward < reward:
                        swarm.bestPos = particle.pos.copy()
                        swarm.bestEncodedPos = particle.encodedPos
                        swarm.bestReward = reward

                    completedSwarm.append(swarm.particles.pop(count))  # Remove it from the swarm

            if step % opt == 0:       # Set count back by o ne
                for otherParticle in swarm.particles:  # For each particle, perform PSO for one step
                        # Each square is 300 meters
                    if dsrc:
                        xdiff = (swarm.bestPos[0]-otherParticle.pos[0])^2
                        ydiff = (swarm.bestPos[1]-otherParticle.pos[1])^2
                        dist = math.sqrt(abs(xdiff + ydiff))

                        if dist <= dsrcDist:
                            particleSwarmOptimization(otherParticle, swarm)
                    elif cv2x:
                        xdiff = (swarm.bestPos[0] - otherParticle.pos[0]) ^ 2
                        ydiff = (swarm.bestPos[1] - otherParticle.pos[1]) ^ 2
                        dist = math.sqrt(abs(xdiff + ydiff))

                        if dist <= cv2xDist:
                            particleSwarmOptimization(otherParticle, swarm)
                    else:
                        particleSwarmOptimization(otherParticle, swarm)
                    count += 1

                if done:
                    break
        # Reduce epsilon (because we need less and less exploration)
        epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)

        # append the episode cumulative reward to the list
        training_rewards.append(cumulative_training_rewards/populationSize)
        if (episode % 1000 == 0):
            print('already made', episode, 'episodes')

    print("Training score over time: " + str(sum(training_rewards) / train_episodes))

    with open('listfile.txt', 'w') as filehandle:
        for listitem in training_rewards:
            filehandle.write('%s\n' % listitem)

    return training_rewards
    #x = range(train_episodes)
    #plt.plot(training_rewards)
    #plt.xlabel('episode')
    #plt.ylabel('Training cumulative reward')
    # plt.savefig('plots/Q-learning_discounted_reward_learning_rate_epsilon_policy.png', dpi=300)

def Qlearn():
    epsilon = 1
    training_rewards = []
    Q = np.zeros((state_size, action_size))

    for episode in range(train_episodes):
        state = env.reset()  # Reset the environment
        cumulative_training_rewards = 0

        for step in range(1000):
            # Choose an action (a) among the possible states (s)
            exp_exp_tradeoff = random.uniform(0, 1)  # choose a random number

            # If this number > epsilon, select the action corresponding to the biggest Q value for this state (Exploitation)
            if exp_exp_tradeoff > epsilon:
                action = np.argmax(Q[state, :])
                # Else choose a random action (Exploration)
            else:
                action = env.action_space.sample()

            # Perform the action (a) and observe the outcome state(s') and reward (r)
            new_state, reward, done, info = env.step(action)

            # Update the Q table using the Bellman equation: Q(s,a):= Q(s,a) + lr [R(s,a) + gamma * max Q(s',a') - Q(s,a)]
            Q[state, action] = Q[state, action] + alpha * (reward + gamma * np.max(Q[new_state, :]) - Q[state, action])
            cumulative_training_rewards += reward  # increment the cumulative reward
            state = new_state  # Update the state

            # If we reach the end of the episode
            if done == True:
                break

        # Reduce epsilon (because we need less and less exploration)
        epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)

        if (episode % 1000 == 0):
            print('already made', episode, 'episodes')
        # append the episode cumulative reward to the list
        training_rewards.append(cumulative_training_rewards)
    return training_rewards

    # TEST PHASE

    test_rewards = []
    frames = []  # for animation

    for episode in range(test_episodes):
        state = env.reset()
        cumulative_test_rewards = 0
        print("****************************************************")
        print("EPISODE ", episode)

        for step in range(max_steps):
            env.render()  # UNCOMMENT IT IF YOU WANT TO SEE THE AGENT PLAYING
            # Take the action (index) that have the maximum expected future reward given that state
            action = np.argmax(Q[state, :])
            new_state, reward, done, info = env.step(action)
            cumulative_test_rewards += reward
            state = new_state

            # Put each rendered frame into dict for animation
            frames.append({
                'frame': env.render(mode='ansi'),
                'state': state,
                'action': action,
                'reward': reward
            }
            )


        test_rewards.append(cumulative_test_rewards)


    env.close()
    print("Test score over time: " + str(sum(test_rewards) / test_episodes))

    def print_frames(frames):
        for i, frame in enumerate(frames):
            clear_output(wait=True)
            print(frame['frame'].getvalue())
            print(f"Timestep: {i + 1}")
            print(f"State: {frame['state']}")
            print(f"Action: {frame['action']}")
            print(f"Reward: {frame['reward']}")
            sleep(.1)

    print_frames(frames)

def calcAvg(rewards):
    avgR = []
    j = 0
    while j <= len(rewards)+1:
        avgR.append(np.mean(rewards[j:j + 20]))
        j = j + 20


    return avgR

#dReward = QPSO(populationSize,1,0)
#qReward = Qlearn()


totRewards = []
for j in range(1,2):
    i = 1
    rewards = []
    for k in range(1,4):
        while i < 200:
            qReward = QPSO(populationSize,0,0,0,i)
            rewards.append(sum(qReward)/train_episodes)
            i = i + 10
    totRewards.append(rewards)
print(totRewards)
#qpReward = QPSO(populationSize,0,0,1)
#del(training_rewards)


#plt.plot(qReward,'b')
#plt.plot(qReward,'r')
#plt.plot(qpReward,'g')
plt.plot(range(1,len(totRewards[0])*11,11),totRewards[0])

plt.xlabel('Steps')
plt.ylabel('Average training reward')
plt.show()