import numpy as np
import math
import matplotlib.pyplot as plt
import gym
import random
from IPython.display import clear_output
from time import sleep
from taxiWorld import taxiWorld

# CREATE THE ENVIRONMENT
#env = gym.make("Taxi-v3")
env = taxiWorld(10,10)
action_size = env.action_space.n
state_size = env.observation_space.n
print("Action space size: ", action_size)
print("State space size: ", state_size)

# INITIALISE Q TABLE TO ZERO
Q = np.zeros((state_size, action_size))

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
highB = 4 #upper boundary of search space
personalFactor = 2.0
socialFactor = 2.0
maxIter = 10000
#populationSize = 30
vMax = 5
inertiaW = np.random.uniform(2.45, 2.6)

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

def QPSO(populationSize):
    epsilon = 1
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
                    action = env.action_space.sample()

                # Perform the action (a) and observe the outcome state(s') and reward (r)
                new_state, reward, done, info = env.step(action)

                # Update the Q table using the Bellman equation: Q(s,a):= Q(s,a) + lr [R(s,a) + gamma * max Q(s',a') - Q(s,a)]
                Q[state, action] = Q[state, action] + alpha * (
                            reward + gamma * np.max(Q[new_state, :]) - Q[state, action])
                cumulative_training_rewards += reward  # increment the cumulative reward
                state = new_state  # Update the state

                # UPDATE PARTICLE
                x, y, passPick, passDrop = env.decode(env.r, env.c,
                                                      new_state)  # decode new state so can update position
                particle.pos = [x, y]  # update position coordinates
                particle.encodedPos = new_state  # update encoded position
                particle.cumulativeReward += reward

                env.s = particle.encodedPos

                # If we reach the end of the episode
                if done:
                    print("Cumulative reward for episode {}: {}".format(episode, cumulative_training_rewards))

                    if swarm.bestReward < reward:
                        swarm.bestPos = particle.pos.copy()
                        swarm.bestEncodedPos = particle.encodedPos
                        swarm.bestReward = reward

                    completedSwarm.append(swarm.particles.pop(count))  # Remove it from the swarm

                    # Set count back by one
                    for otherParticle in swarm.particles:  # For each particle, perform PSO for one step
                        particleSwarmOptimization(otherParticle, swarm)

                    break

                count += 1

            if done:
                break
        # Reduce epsilon (because we need less and less exploration)
        epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)

        # append the episode cumulative reward to the list
        training_rewards.append(cumulative_training_rewards)

    print("Training score over time: " + str(sum(training_rewards) / train_episodes))

    with open('listfile.txt', 'w') as filehandle:
        for listitem in training_rewards:
            filehandle.write('%s\n' % listitem)

    x = range(train_episodes)
    plt.plot(training_rewards)
    plt.xlabel('episode')
    plt.ylabel('Training cumulative reward')
    # plt.savefig('plots/Q-learning_discounted_reward_learning_rate_epsilon_policy.png', dpi=300)
    plt.show()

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

            if done:
                print("Cumulative reward for episode {}: {}".format(episode, cumulative_test_rewards))
                break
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


QPSO(10)