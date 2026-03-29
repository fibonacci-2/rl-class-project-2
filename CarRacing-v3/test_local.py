"""Local test script — does NOT modify evaulation.py."""
import numpy as np
import imageio.v2 as imageio
from xxx import xxxAgent, make_env


def evaluation(env=None, agent=None, testcase=[0, 2]):
    rets = []
    for ep in range(len(testcase)):
        frames = []
        obs, info = env.reset(seed=testcase[ep])
        agent.reset_frame_buffer()
        done = False
        ep_ret = 0.0
        while not done:
            frames.append(env.render())
            action = agent.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_ret += float(reward)
        print(f"Test case {ep} --- score: {ep_ret:.2f}")
        imageio.mimsave(f"testcase{ep}.gif", frames, fps=30)
        rets.append(ep_ret)
    env.close()
    return float(np.sum(rets))


if __name__ == "__main__":
    env = make_env(render_mode="rgb_array")
    agent = xxxAgent()
    agent.load_parameter("carracing_ppo.pt")
    total = evaluation(env=env, agent=agent, testcase=[0, 2])
    print(f"Final eval: {total:.2f}")
