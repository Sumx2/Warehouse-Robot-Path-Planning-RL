import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import time
from env import WarehouseEnv
from q_learning import QLearning
from sarsa import SARSA
from double_q import DoubleQLearning
from utils import render_grid

try:
    from dqn import DQNAgent
    HAS_DQN = True
except ImportError:
    HAS_DQN = False

st.set_page_config(layout='wide')
st.title('📦 Smart Warehouse MARL: Continuous Logistics')

def get_state_vector(env, agent_idx):
    my_pos = env.agents[agent_idx]
    my_goal = env.goals[agent_idx]
    other_idx = 1 if agent_idx == 0 else 0
    other_pos = env.agents[other_idx]
    return np.array([my_pos[0], my_pos[1], my_goal[0], my_goal[1], other_pos[0], other_pos[1]], dtype=np.float32)

def get_tabular_state(env, agent_idx):
    my_pos = env.agents[agent_idx]
    my_goal = env.goals[agent_idx]
    other_idx = 1 if agent_idx == 0 else 0
    other_pos = env.agents[other_idx]
    return f"{my_pos[0]},{my_pos[1]}|{my_goal[0]},{my_goal[1]}|{other_pos[0]},{other_pos[1]}"

def train(algo_name, episodes=300):
    env = WarehouseEnv()
    
    # PARAMETER SHARING: A single agent brain is instantiated
    if algo_name=='Q Learning':
        agent = QLearning(5)
    elif algo_name=='SARSA':
        agent = SARSA(5)
    elif algo_name == 'DQN' and HAS_DQN:
        agent = DQNAgent(5, input_dim=6)
    else:
        agent = DoubleQLearning(5)

    rewards = []
    deliveries_list = []
    collisions = 0
    best_path = []
    best_path_goals = []
    best_reward = -10**9
    
    progress_text = f"Training {algo_name}..."
    my_bar = st.progress(0, text=progress_text)
    
    EPISODE_STEPS = 150
    
    for ep in range(episodes):
        env.reset()
        path = [env.agents.copy()]
        path_goals = [env.goals.copy()]
        total_reward = 0
        
        # Get initial states
        s_vecs = [get_state_vector(env, i) for i in range(2)]
        s_strs = [get_tabular_state(env, i) for i in range(2)]
        
        actions = []
        for i in range(2):
            if algo_name == 'DQN':
                actions.append(agent.choose_action(s_vecs[i]))
            else:
                actions.append(agent.choose_action(s_strs[i]))
                
        for _ in range(EPISODE_STEPS):
            ns, r = env.step(actions)
            path.append(env.agents.copy())
            path_goals.append(env.goals.copy())
            
            ns_vecs = [get_state_vector(env, i) for i in range(2)]
            ns_strs = [get_tabular_state(env, i) for i in range(2)]
            
            for i in range(2):
                done = False # In continuous, it's never truly "done" until episode max steps
                
                if algo_name == 'DQN':
                    agent.update(s_vecs[i], actions[i], r[i], ns_vecs[i], done)
                    actions[i] = agent.choose_action(ns_vecs[i])
                elif algo_name=='SARSA':
                    na = agent.choose_action(ns_strs[i])
                    agent.update(s_strs[i], actions[i], r[i], ns_strs[i], na)
                    actions[i] = na
                else:
                    agent.update(s_strs[i], actions[i], r[i], ns_strs[i])
                    actions[i] = agent.choose_action(ns_strs[i])
                    
                if r[i] <= -15:
                    collisions += 1
                    
            total_reward += sum(r)
            s_vecs = ns_vecs
            s_strs = ns_strs
            
        rewards.append(total_reward)
        total_deliveries = sum(env.deliveries)
        deliveries_list.append(total_deliveries)
        
        if total_reward > best_reward:
            best_reward = total_reward
            best_path = path.copy()
            best_path_goals = path_goals.copy()
            
        if (ep + 1) % max(1, (episodes // 100)) == 0:
            my_bar.progress((ep + 1) / episodes, text=f"Training {algo_name}... ({ep+1}/{episodes})")
            
    my_bar.empty()
    return env, rewards, deliveries_list, collisions, best_path, best_path_goals

episodes = st.sidebar.slider('Training Episodes', 100, 1000, 300, 100)
algorithms_to_run = st.sidebar.multiselect('Select Algorithms', 
                                           ['Q Learning', 'SARSA', 'Double Q', 'DQN'] if HAS_DQN else ['Q Learning', 'SARSA', 'Double Q'],
                                           default=['Q Learning', 'SARSA', 'Double Q', 'DQN'] if HAS_DQN else ['Q Learning', 'SARSA', 'Double Q'])

if st.sidebar.button('Train Models'):
    result={}
    for n in algorithms_to_run:
        result[n] = train(n, episodes)

    st.header('📊 Performance Analytics (Continuous Deliveries)')
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader('Smoothed Reward Curve')
        df_rewards = pd.DataFrame({n: result[n][1] for n in algorithms_to_run})
        window_size = max(1, episodes // 20)
        df_smoothed = df_rewards.rolling(window=window_size).mean()
        st.line_chart(df_smoothed)
        
    with col2:
        st.subheader('Deliveries per Episode (Moving Average)')
        df_deliv = pd.DataFrame({n: result[n][2] for n in algorithms_to_run})
        df_deliv_smoothed = df_deliv.rolling(window=window_size).mean()
        st.line_chart(df_deliv_smoothed)

    st.subheader('Metrics Comparison')
    rows=[]
    for n in algorithms_to_run:
        env, r, deliv, c, p, pg = result[n]
        rows.append([n, round(sum(deliv)/len(deliv), 2), c, round(sum(r)/len(r), 2)])
    table = pd.DataFrame(rows, columns=['Algorithm', 'Avg Deliveries', 'Total Collisions', 'Avg Reward'])
    
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**Avg Deliveries per Episode**")
        st.bar_chart(table.set_index('Algorithm')['Avg Deliveries'])
    with col4:
        st.markdown("**Total Collisions**")
        st.bar_chart(table.set_index('Algorithm')['Collisions' if 'Collisions' in table.columns else 'Total Collisions'])
        
    st.dataframe(table, use_container_width=True)

    best_algo = table.sort_values('Avg Deliveries', ascending=False).iloc[0]['Algorithm']
    st.success(f'🏆 Best Performing Algorithm: {best_algo}')
    
    env, reward, deliv, col, path, path_goals = result[best_algo]
    
    st.header('🎥 Best Episode Simulation')
    st.write("Watch the agents continuously pick up and deliver packages.")
    
    plot_placeholder = st.empty()
    import matplotlib.patches as patches
    
    for step_idx in range(len(path)):
        current_positions = path[step_idx]
        current_goals = path_goals[step_idx]
        
        # Premium Dark Theme Figure
        fig, ax = plt.subplots(figsize=(7, 7), facecolor='#0E1117')
        ax.set_facecolor('#1E1E24')
        ax.set_xlim(-0.5, env.size - 0.5)
        ax.set_ylim(-0.5, env.size - 0.5)
        
        # Remove axis ticks and labels
        ax.set_xticks(np.arange(-0.5, env.size, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, env.size, 1), minor=True)
        ax.grid(which='minor', color='#333333', linestyle='-', linewidth=1.5)
        ax.tick_params(which='both', bottom=False, left=False, labelbottom=False, labelleft=False)
        
        # Draw 3D-like obstacles
        for o in env.obstacles:
            # Drop shadow
            ax.add_patch(patches.FancyBboxPatch((o[1]-0.45, o[0]-0.45), 0.9, 0.9, boxstyle="round,pad=0.05", color='#111111'))
            # Main block
            ax.add_patch(patches.FancyBboxPatch((o[1]-0.48, o[0]-0.48), 0.9, 0.9, boxstyle="round,pad=0.05", color='#4B5563', ec='#374151', lw=1.5))
            
        # Draw Drop Zones with glowing neon effect
        goal_colors = ['#10B981', '#3B82F6'] # Neon Green, Neon Blue
        for i, g in enumerate(current_goals):
            gc = goal_colors[i]
            # Outer glow
            ax.add_patch(plt.Rectangle((g[1]-0.45, g[0]-0.45), 0.9, 0.9, color=gc, alpha=0.15))
            # Dashed boundary
            ax.add_patch(plt.Rectangle((g[1]-0.45, g[0]-0.45), 0.9, 0.9, fill=False, edgecolor=gc, linestyle='--', linewidth=2, alpha=0.8))
            ax.text(g[1], g[0], f'DROP\n{i+1}', ha='center', va='center', fontweight='900', fontsize=10, color=gc, family='sans-serif')
            
        # Draw Premium Robots
        robot_colors = ['#34D399', '#60A5FA'] # Bright Green, Bright Blue
        for i, pos in enumerate(current_positions):
            rc = robot_colors[i]
            # Robot Chassis (Circle with border)
            ax.add_patch(patches.Circle((pos[1], pos[0]), 0.35, facecolor='#1F2937', edgecolor=rc, linewidth=2.5, zorder=5))
            # Inner glowing core
            ax.add_patch(patches.Circle((pos[1], pos[0]), 0.15, facecolor=rc, zorder=6))
            ax.text(pos[1], pos[0]+0.6, f'AGV {i+1}', ha='center', va='center', fontsize=9, fontweight='bold', color=rc, zorder=7)
            
        ax.invert_yaxis()
        
        # Premium Title
        ax.set_title(f'Continuous Logistics Simulation • Step: {step_idx} / {len(path)-1}', color='white', fontsize=12, pad=15, fontweight='bold')
        
        plot_placeholder.pyplot(fig)
        plt.close(fig)
        time.sleep(0.1) # Faster animation for 150 steps