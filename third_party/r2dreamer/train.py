import atexit
import pathlib
import sys
import warnings

import hydra
import torch
from omegaconf import OmegaConf
from torchrl.record.loggers.wandb import WandbLogger

import tools
from buffer import Buffer
from co_imaginer.run import Checkpointer
from dreamer import Dreamer
from envs import make_envs
from trainer import OnlineTrainer, checkpoint_state

warnings.filterwarnings("ignore")
sys.path.append(str(pathlib.Path(__file__).parent))
# torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


@hydra.main(version_base=None, config_path="configs", config_name="configs")
def main(config):
    tools.set_seed_everywhere(config.seed)
    if config.deterministic_run:
        tools.enable_deterministic_run()
    logdir = pathlib.Path(config.logdir).expanduser()
    logdir.mkdir(parents=True, exist_ok=True)

    # Mirror stdout/stderr to a file under logdir while keeping console output.
    console_f = tools.setup_console_log(logdir, filename="console.log")
    atexit.register(lambda: console_f.close())

    print("Logdir", logdir)

    method = "idreamer" if "n_agents" in config.env else "dreamerv3"
    # Name CoDreamer runs separately so their logs and W&B IDs never mix with IDreamer.
    if config.model.comm.enabled:
        method = "codreamer"
    if config.model.comm.enabled and config.model.comm.graph_mode == "rebuilt":
        method = "codreamer_rebuilt"
    if config.model.comm.enabled and config.model.comm.links == "realistic":
        method = f"{method}_realistic"
        comm = config.model.comm
        if comm.get("should_sample_imagined", False):
            method = f"{method}_sampled"
        if comm.get("chooser", "nearest") == "learned":
            method = f"{method}_learned"
        if comm.k_receive != 2:
            method = f"{method}_k{'all' if comm.k_receive is None else comm.k_receive}"
    agents = f"_n{config.env.n_agents}" if "n_agents" in config.env else ""
    run_name = f"{method}_{config.env.task}{agents}_s{config.seed}"
    checkpointer = Checkpointer(logdir, config.checkpoint_minutes)
    resumed = None
    if config.resume:
        final = logdir / "latest.pt"
        saved = [checkpointer.load(), torch.load(final) if final.exists() else None]
        saved = [state for state in saved if state is not None and "replay" in state]
        if not saved:
            raise FileNotFoundError(f"resume=True but {logdir} has no resumable checkpoint")
        resumed = max(saved, key=lambda state: state["step"])
    if resumed is not None:
        run_name = f"{run_name}_from{resumed['step']}"
    writer = WandbLogger(
        exp_name=run_name,
        save_dir=str(logdir),
        id=run_name,
        project=config.wandb_project,
        entity=config.wandb_entity,
        resume="never",
        config=OmegaConf.to_container(config, resolve=True),
    )
    logger = tools.Logger(logdir, writer)

    replay_buffer = Buffer(config.buffer)

    print("Create envs.")
    train_envs, eval_envs, obs_space, act_space = make_envs(config.env)

    print("Simulate agent.")
    agent = Dreamer(
        config.model,
        obs_space,
        act_space,
    ).to(config.device)
    if resumed is not None:
        agent.load_state_dict(resumed["agent_state_dict"])
        tools.recursively_load_optim_state_dict(agent, resumed["optims_state_dict"])
        agent._scheduler.load_state_dict(resumed["scheduler"])
        replay_buffer.load_state_dict(resumed["replay"])
        print(f"Resumed at step {resumed['step']} with {replay_buffer.count()} replayed steps.")

    policy_trainer = OnlineTrainer(config.trainer, replay_buffer, logger, logdir, train_envs, eval_envs, checkpointer)
    policy_trainer.begin(agent)

    torch.save(checkpoint_state(agent, replay_buffer, replay_buffer.count()), logdir / "latest.pt")
    writer.experiment.finish()


if __name__ == "__main__":
    main()
