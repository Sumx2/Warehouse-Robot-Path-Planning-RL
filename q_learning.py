import numpy as np, random
class QLearning:
    def __init__(self,n):
        self.q={}; self.alpha=0.1; self.gamma=0.95; self.epsilon=0.2; self.n=n
    def get(self,s):
        if s not in self.q: self.q[s]=np.zeros(self.n)
        return self.q[s]
    def choose_action(self,s):
        if random.random()<self.epsilon: return random.randint(0,self.n-1)
        return int(np.argmax(self.get(s)))
    def update(self,s,a,r,s2):
        q=self.get(s)
        q[a]+=self.alpha*(r+self.gamma*np.max(self.get(s2))-q[a])