import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import gymnasium as gym
from model import StateActionPredictor
from constants import *
from register import *
import multiprocessing as mp
import logging
import os
import pyro
from collections import defaultdict
import pickle


if mp.get_start_method(allow_none=True) is None:
    mp.set_start_method('spawn')

def setup_logger(name, log_file, level=logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)

    
    if not logger.handlers:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        logger.propagate = False

    return logger

class StateTracker:
    def __init__(self, state_dim=9, discretization_bins=20):
        self.state_dim = state_dim
        self.bins = discretization_bins
        self.visited_states = set()
        self.state_counts = defaultdict(int)
        self.state_history = []
        
    def add_state(self, state):
        
        discretized = tuple(np.clip(
            (state * self.bins).astype(int), 
            0, self.bins - 1
        ))
        
        self.visited_states.add(discretized)
        self.state_counts[discretized] += 1
        self.state_history.append(state.copy())
        
    def get_coverage_stats(self):
        total_possible = self.bins ** self.state_dim
        unique_visited = len(self.visited_states)
        coverage_ratio = unique_visited / total_possible
        
        return {
            'unique_states_visited': unique_visited,
            'total_possible_states': total_possible,
            'coverage_ratio': coverage_ratio,
            'total_state_visits': len(self.state_history),
            'revisit_ratio': (len(self.state_history) - unique_visited) / max(len(self.state_history), 1)
        }

class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim=9, discrete_actions=3, param_dims=[1, 1, 1]):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(obs_dim, 128)
        self.fc2 = nn.Linear(128, 256)
        self.lstm = nn.LSTMCell(256, 256)
        self.actor_discrete = nn.Linear(256, discrete_actions)
        self.actor_params = nn.ModuleList([
            nn.Linear(256, dim) for dim in param_dims
        ])
        self.critic = nn.Linear(256, 1)
        
    def forward(self, x, h, c):
        x = F.elu(self.fc1(x))
        x = F.elu(self.fc2(x))
        h, c = self.lstm(x, (h, c))
        discrete_logits = self.actor_discrete(h)
        params = [param(h) for param in self.actor_params]
        value = self.critic(h)
        return discrete_logits, params, value, h, c

def worker(process_id, global_policy, global_predictor, global_optimizer, global_predictor_optimizer, 
          global_counter, results_queue, method, device):
    pyro.clear_param_store()
    torch.cuda.empty_cache()
    os.makedirs(f"{LOGS_DIR}/{method}", exist_ok=True)
    os.makedirs(f"{RESULTS_DIR}/{method}", exist_ok=True)
    
    logger = setup_logger(f"{method}_worker_{process_id}", 
                         f"{LOGS_DIR}/{method}/{method}_worker_{process_id}.log", level=logging.DEBUG)
    logger.info(f"Worker {process_id} started with method: {method} on device: {device}")

    try:
        env = gym.make('CustomPlatform-v0', render_mode=None)
        local_policy = PolicyNetwork().to(device)
        local_policy.load_state_dict(global_policy.state_dict())

        if method in ['icm', 'bnn-icm']:
            local_predictor = StateActionPredictor(logger, device).to(device)
            local_predictor.load_state_dict(global_predictor.state_dict())
            local_predictor.set_method(method)

        
        episode_rewards = []
        external_rewards = []
        intrinsic_rewards = []
        inv_losses = []
        forward_losses = []
        state_tracker = StateTracker()

        for episode in range(MAX_EPISODES):
            obs, _ = env.reset()
            state = obs[0].astype(np.float32)
            hx, cx = torch.zeros(1, 256).to(device), torch.zeros(1, 256).to(device)
            
            total_reward = 0
            total_external_reward = 0
            total_intrinsic_reward = 0
            log_probs, values, rewards, entropies = [], [], [], []

            for step in range(MAX_STEPS):
                
                state_tracker.add_state(state)
                
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                discrete_logits, params, value, hx, cx = local_policy(state_tensor, hx, cx)

                discrete_dist = torch.distributions.Categorical(logits=discrete_logits)
                discrete_action = discrete_dist.sample()
                discrete_log_prob = discrete_dist.log_prob(discrete_action)
                discrete_entropy = discrete_dist.entropy()

                param_dists = [torch.distributions.Normal(param, 0.1) for param in params]
                param_actions = [dist.sample() for dist in param_dists]
                param_log_probs = [dist.log_prob(act).sum(dim=-1) for dist, act in zip(param_dists, param_actions)]
                param_entropies = [dist.entropy().sum() for dist in param_dists]

                param_clamped = [
                    param_actions[0].clamp(0, 30.0),
                    param_actions[1].clamp(0, 720.0),
                    param_actions[2].clamp(0, 430.0)
                ]

                action = (discrete_action.item(), tuple(p.cpu().numpy()[0] for p in param_clamped))
                next_obs, external_reward, terminated, truncated, _ = env.step(action)
                next_state = next_obs[0].astype(np.float32)
                done = terminated or truncated

                
                intrinsic_reward = 0
                if method in ['icm', 'bnn-icm']:
                    s1 = torch.FloatTensor(state).unsqueeze(0).to(device)
                    s2 = torch.FloatTensor(next_state).unsqueeze(0).to(device)
                    a_tensor = torch.FloatTensor([[discrete_action.item()] + [p.item() for p in param_clamped]]).to(device)
                    intrinsic_reward = local_predictor.pred_bonus(s1, s2, a_tensor)

                    
                    if method == 'bnn-icm':
                        inv_loss, phi_s1, asample, phi_s2 = local_predictor(s1, s2, a_tensor)
                        try:
                            forward_loss = local_predictor.svi.step(phi_s1, asample, phi_s2)
                            forward_loss = torch.tensor(forward_loss, device=device, requires_grad=True)
                        except Exception as e:
                            logger.warning(f"BNN SVI step failed: {e}, using fallback")
                            forward_loss = torch.tensor(0.1, device=device, requires_grad=True)
                    else:
                        inv_loss, phi_s1, asample, phi_s2, forward_loss = local_predictor(s1, s2, a_tensor)

                    inv_losses.append(inv_loss.item())
                    forward_losses.append(forward_loss.item() if isinstance(forward_loss, torch.Tensor) else forward_loss)

                
                total_external_reward += external_reward
                total_intrinsic_reward += intrinsic_reward
                combined_reward = external_reward + intrinsic_reward
                total_reward += combined_reward
                
                rewards.append(combined_reward)
                log_probs.append(discrete_log_prob + sum(param_log_probs))
                values.append(value)
                entropies.append(discrete_entropy + sum(param_entropies))
                state = next_state
                global_counter.value += 1
                
                if done or step == MAX_STEPS - 1:
                    break

            
            R = 0 if done else local_policy(torch.FloatTensor(state).unsqueeze(0).to(device), hx, cx)[2].item()
            returns = []
            for r in rewards[::-1]:
                R = r + GAMMA * R
                returns.insert(0, R)
            returns = torch.FloatTensor(returns).to(device)
            log_probs = torch.cat(log_probs)
            values = torch.cat(values)
            entropies = torch.cat(entropies)
            advantages = returns - values.squeeze()

            
            actor_loss = -(log_probs * advantages.detach()).mean()
            critic_loss = advantages.pow(2).mean()
            entropy_loss = -ENTROPY_BETA * entropies.mean()
            policy_loss = actor_loss + critic_loss + entropy_loss

            
            logger.info(f"Worker {process_id}, Ep {episode}: "
                       f"TotalReward={total_reward:.8f}, "
                       f"ExternalReward={total_external_reward:.8f}, "
                       f"IntrinsicReward={total_intrinsic_reward:.8f}, "
                       f"Actor={actor_loss.item():.4f}, "
                       f"Critic={critic_loss.item():.4f}, "
                       f"Entropy={entropy_loss.item():.4f}")

            
            if global_optimizer is not None:
                global_optimizer.zero_grad()
                policy_loss.backward(retain_graph=True)
                
                for global_param, local_param in zip(global_policy.parameters(), local_policy.parameters()):
                    if local_param.grad is not None:
                        if global_param.grad is None:
                            global_param.grad = local_param.grad.clone()
                        else:
                            global_param.grad += local_param.grad.clone()
                
                global_optimizer.step()

            
            if method in ['icm', 'bnn-icm'] and global_predictor_optimizer is not None:
                if method == 'bnn-icm':
                    predictor_loss = (1 - BETA) * inv_loss + BETA * forward_loss
                    logger.info(f"Worker {process_id}, Ep {episode}: "
                               f"InvLoss={inv_loss.item():.4f}, "
                               f"ForwardLoss={forward_loss.item():.4f}, "
                               f"PredLoss={predictor_loss.item():.4f}")
                else:
                    predictor_loss = (1 - BETA) * inv_loss + BETA * forward_loss
                    logger.info(f"Worker {process_id}, Ep {episode}: "
                               f"InvLoss={inv_loss.item():.4f}, "
                               f"ForwardLoss={forward_loss.item():.4f}, "
                               f"PredLoss={predictor_loss.item():.4f}")

                if method != 'bnn-icm':
                    global_predictor_optimizer.zero_grad()
                    predictor_loss.backward()
                    
                    for global_param, local_param in zip(global_predictor.parameters(), local_predictor.parameters()):
                        if local_param.grad is not None:
                            if global_param.grad is None:
                                global_param.grad = local_param.grad.clone()
                            else:
                                global_param.grad += local_param.grad.clone()
                    
                    global_predictor_optimizer.step()

            
            episode_rewards.append(total_reward)
            external_rewards.append(total_external_reward)
            intrinsic_rewards.append(total_intrinsic_reward)
            
            
            results_queue.put({
                'total_reward': total_reward,
                'external_reward': total_external_reward,
                'intrinsic_reward': total_intrinsic_reward,
                'worker_id': process_id
            })

            
            if episode % 100 == 0:
                
                coverage_stats = state_tracker.get_coverage_stats()
                logger.info(f"Worker {process_id}, Ep {episode}: "
                            f"State Coverage: {coverage_stats['unique_states_visited']}/{coverage_stats['total_possible_states']} "
                            f"({coverage_stats['coverage_ratio']:.4f}), "
                            f"Revisit Ratio: {coverage_stats['revisit_ratio']:.4f}")

                
                save_data = {
                    'total_rewards': np.array(episode_rewards, dtype=np.float32),
                    'external_rewards': np.array(external_rewards, dtype=np.float32),
                    'intrinsic_rewards': np.array(intrinsic_rewards, dtype=np.float32),
                    'inv_losses': np.array(inv_losses, dtype=np.float32),
                    'forward_losses': np.array(forward_losses, dtype=np.float32),
                    'coverage_stats': coverage_stats,
                    'state_history': state_tracker.state_history[-1000:] if len(state_tracker.state_history) > 1000 else state_tracker.state_history
                }

                np.save(f'{RESULTS_DIR}/{method}/worker_{process_id}_data.npy', save_data)

                
                with open(f'{RESULTS_DIR}/{method}/worker_{process_id}_state_tracker.pkl', 'wb') as f:
                    pickle.dump(state_tracker, f)


            if global_counter.value > MAX_FRAMES:
                logger.info(f"Worker {process_id} hit MAX_FRAMES: {global_counter.value}")
                break

        logger.info(f"Worker {process_id} finished {len(episode_rewards)} episodes")
        
        
        final_coverage_stats = state_tracker.get_coverage_stats()
        final_data = {
            'total_rewards': np.array(episode_rewards, dtype=np.float32),
            'external_rewards': np.array(external_rewards, dtype=np.float32),
            'intrinsic_rewards': np.array(intrinsic_rewards, dtype=np.float32),
            'inv_losses': np.array(inv_losses, dtype=np.float32),
            'forward_losses': np.array(forward_losses, dtype=np.float32),
            'final_coverage_stats': final_coverage_stats
        }

        np.save(f'{RESULTS_DIR}/{method}/worker_{process_id}_final_data.npy', final_data)

        with open(f'{RESULTS_DIR}/{method}/worker_{process_id}_final_state_tracker.pkl', 'wb') as f:
            pickle.dump(state_tracker, f)

        
    except Exception as e:
        logger.error(f"Worker {process_id} failed: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        raise
    finally:
        env.close()

def train(method='vanilla', logger=None):
    os.makedirs(f"{LOGS_DIR}/{method}", exist_ok=True)
    os.makedirs(f"{RESULTS_DIR}/{method}", exist_ok=True)
    
    if logger is None:
        logger = setup_logger(method, f"{LOGS_DIR}/{method}.log")
    logger.info(f"Starting training with method: {method}")
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {device}")
        
        env = gym.make('CustomPlatform-v0', render_mode=None)
        
        
        global_policy = PolicyNetwork().to(device)
        global_policy.share_memory()
        
        global_predictor = None
        if method in ['icm', 'bnn-icm']:
            global_predictor = StateActionPredictor(logger, device).to(device)
            global_predictor.set_method(method)
            global_predictor.share_memory()
        
        
        global_optimizer = optim.Adam(global_policy.parameters(), lr=LEARNING_RATE)
        global_predictor_optimizer = None
        if global_predictor is not None and method != 'bnn-icm':
            global_predictor_optimizer = optim.Adam(global_predictor.parameters(), lr=LEARNING_RATE)
        
        
        global_counter = mp.Value('i', 0)
        results_queue = mp.Queue()
        
        
        processes = []
        logger.info(f"Starting {NUM_WORKERS} worker processes")
        
        for process_id in range(NUM_WORKERS):
            p = mp.Process(
                target=worker,
                args=(
                    process_id,
                    global_policy,
                    global_predictor,
                    global_optimizer,
                    global_predictor_optimizer,
                    global_counter,
                    results_queue,
                    method,
                    device
                )
            )
            p.start()
            processes.append(p)
            logger.info(f"Started worker process {process_id}")

        
        total_rewards = []
        external_rewards = []
        intrinsic_rewards = []
        worker_results = defaultdict(list)
        completed_episodes = 0
        
        try:
            while completed_episodes < MAX_EPISODES and global_counter.value < MAX_FRAMES:
                try:
                    result = results_queue.get(timeout=10.0)
                    
                    total_rewards.append(result['total_reward'])
                    external_rewards.append(result['external_reward'])
                    intrinsic_rewards.append(result['intrinsic_reward'])
                    worker_results[result['worker_id']].append(result)
                    completed_episodes += 1
                    
                    if completed_episodes % 100 == 0:
                        avg_total = np.mean(total_rewards[-100:])
                        avg_external = np.mean(external_rewards[-100:])
                        avg_intrinsic = np.mean(intrinsic_rewards[-100:])
                        
                        logger.info(f"Method {method}: Completed {completed_episodes} episodes, "
                                  f"Avg Total Reward: {avg_total:.8f}, "
                                  f"Avg External Reward: {avg_external:.8f}, "
                                  f"Avg Intrinsic Reward: {avg_intrinsic:.8f}, "
                                  f"Total frames: {global_counter.value}")
                        
                        if avg_total > 1000 and completed_episodes >= 500:
                            logger.info(f"Early stopping - good performance achieved")
                            break
                            
                except Exception as e:
                    logger.warning(f"Timeout or error getting reward: {e}")
                    alive_processes = [p for p in processes if p.is_alive()]
                    if not alive_processes:
                        logger.info("All worker processes finished")
                        break
                    continue

        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
        
        
        logger.info("Terminating worker processes")
        for p in processes:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)
                if p.is_alive():
                    logger.warning(f"Process {p.pid} did not terminate gracefully, killing")
                    p.kill()
                    p.join()

        
        try:
            while not results_queue.empty():
                result = results_queue.get_nowait()
                total_rewards.append(result['total_reward'])
                external_rewards.append(result['external_reward'])
                intrinsic_rewards.append(result['intrinsic_reward'])
                completed_episodes += 1
        except:
            pass

        logger.info(f"Training completed for method {method} with {len(total_rewards)} episodes")
        logger.info(f"Final avg total reward (last 100): {np.mean(total_rewards[-100:]):.8f}")
        logger.info(f"Final avg external reward (last 100): {np.mean(external_rewards[-100:]):.8f}")
        logger.info(f"Final avg intrinsic reward (last 100): {np.mean(intrinsic_rewards[-100:]):.8f}")
        
        
        final_results = {
            'total_rewards': np.array(total_rewards),
            'external_rewards': np.array(external_rewards),
            'intrinsic_rewards': np.array(intrinsic_rewards),
            'method': method,
            'completed_episodes': completed_episodes,
            'total_frames': global_counter.value,
            'worker_results': dict(worker_results)
        }
        
        np.save(f'{RESULTS_DIR}/results_{method}_comprehensive.npy', final_results)
        
        return final_results

    except Exception as e:
        logger.error(f"Training failed for method {method}: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        raise
    finally:
        env.close()
