import numpy as np, random
class DoubleQLearning:
    def __init__(self,n):
        self.q1={}; self.q2={}; self.alpha=0.1; self.gamma=0.95; self.epsilon=0.2; self.n=n
    def get(self,q,s):
        if s not in q: q[s]=np.zeros(self.n)
        return q[s]
    def choose_action(self,s):
        if random.random()<self.epsilon: return random.randint(0,self.n-1)
        return int(np.argmax(self.get(self.q1,s)+self.get(self.q2,s)))
    def update(self,s,a,r,s2):
        if random.random()<0.5:
            q=self.get(self.q1,s); nxt=self.get(self.q2,s2)
            q[a]+=self.alpha*(r+self.gamma*nxt[np.argmax(q)]-q[a])
        else:
            q=self.get(self.q2,s); nxt=self.get(self.q1,s2)
            q[a]+=self.alpha*(r+self.gamma*nxt[np.argmax(q)]-q[a])