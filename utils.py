import numpy as np

def render_grid(env):
    grid=np.full((env.size,env.size),'Empty',dtype=object)
    for o in env.obstacles: grid[o]='Obstacle'
    for i,g in enumerate(env.goals): grid[g]=f'Goal {i+1}'
    for i,a in enumerate(env.agents): grid[a]=f'Robot {i+1}'
    return grid