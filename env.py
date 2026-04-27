import numpy as np, random
ACTIONS=[(0,1),(0,-1),(1,0),(-1,0),(0,0)]

class WarehouseEnv:
    def __init__(self,size=8,n_agents=2):
        self.size=size; self.n_agents=n_agents
        self.reset()

    def random_cell(self):
        return (random.randint(0,self.size-1),random.randint(0,self.size-1))

    def reset(self):
        self.obstacles=[(2,2),(3,3),(1,4),(4,2),(5,5),(6,1)]
        self.agents=[]; self.goals=[]
        self.deliveries = [0] * self.n_agents
        
        while len(self.agents)<self.n_agents:
            p=self.random_cell()
            if p not in self.obstacles and p not in self.agents:
                self.agents.append(p)
        while len(self.goals)<self.n_agents:
            g=self.random_cell()
            if g not in self.obstacles and g not in self.agents and g not in self.goals:
                self.goals.append(g)
        return self.agents

    def step(self,actions):
        rewards=[]; new=[]
        for i,a in enumerate(actions):
            if np.random.rand()<0.1:
                a=np.random.randint(0,5)
            x,y=self.agents[i]; dx,dy=ACTIONS[a]
            nx,ny=x+dx,y+dy
            gx,gy=self.goals[i]
            old=abs(x-gx)+abs(y-gy)
            r=-1
            if nx<0 or ny<0 or nx>=self.size or ny>=self.size or (nx,ny) in self.obstacles:
                nx,ny=x,y; r-=10
            if (nx,ny) in new:
                r-=15
            newd=abs(nx-gx)+abs(ny-gy)
            r += 1 if newd<old else -1
            
            if (nx,ny)==self.goals[i]:
                r += 100
                self.deliveries[i] += 1
                new_goal = self.random_cell()
                while new_goal in self.obstacles or new_goal == (nx,ny) or new_goal in self.goals:
                    new_goal = self.random_cell()
                self.goals[i] = new_goal
                
            new.append((nx,ny)); rewards.append(r)
        self.agents=new
        return new,rewards