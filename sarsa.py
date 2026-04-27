import random
class SARSA:
    def __init__(self,n):
        self.q={}; self.alpha=0.1; self.gamma=0.95; self.epsilon=0.2; self.n=n
    def get(self,s):
        if s not in self.q: self.q[s]=[0]*self.n
        return self.q[s]
    def choose_action(self,s):
        if random.random()<self.epsilon: return random.randint(0,self.n-1)
        vals=self.get(s); return vals.index(max(vals))
    def update(self,s,a,r,s2,a2):
        q=self.get(s)
        q[a]+=self.alpha*(r+self.gamma*self.get(s2)[a2]-q[a])