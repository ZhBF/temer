import multiprocessing as mp
import traceback
from typing import Any, Callable, Protocol

import numpy as np

from temer.specs import EnvironmentBatch, EnvironmentSpec, EnvironmentStep, RepresentationBatch


class SingleEnvironment(Protocol):
    """Defines the single-instance contract used by vectorization backends."""

    spec: EnvironmentSpec

    def reset(self, seed: int | None = None) -> EnvironmentBatch:
        """Start the instance and return its batch-of-one observation."""
        ...

    def step(self, actions: np.ndarray) -> EnvironmentStep:
        """Advance the instance using one action per agent."""
        ...

    def reset_done(self, done: bool) -> EnvironmentBatch:
        """Reset the instance only when its episode has ended."""
        ...

    def close(self) -> None:
        """Release resources owned by the instance."""
        ...


class MultiprocessVectorEnv:
    """Run independent environment instances concurrently in spawned worker processes.

    With num_envs == 1 the instance runs in the calling process. Instance i is reset with seed + i.
    """

    def __init__(self, num_envs: int, make_single_env: Callable[[], SingleEnvironment]):
        self.num_envs = int(num_envs)
        if self.num_envs <= 0:
            raise ValueError("environment.num_envs must be positive")
        self._local_env: SingleEnvironment | None = None
        self._workers: list[_EnvironmentWorker] = []
        if self.num_envs == 1:
            self._local_env = make_single_env()
            self.spec = self._local_env.spec
            return

        for index in range(self.num_envs):
            self._workers.append(_EnvironmentWorker(make_single_env, index))
        try:
            specs = [worker.receive("ready") for worker in self._workers]
        except Exception:
            self.close()
            raise
        self.spec = specs[0]
        if any(spec != self.spec for spec in specs[1:]):
            self.close()
            raise ValueError("all vectorized environments must expose identical specs")

    def reset(self, seed: int | None = None) -> EnvironmentBatch:
        """Reset all instances concurrently with deterministic seed offsets."""
        if self._local_env is not None:
            return self._local_env.reset(seed)
        payloads = [None if seed is None else seed + index for index in range(self.num_envs)]
        return stack_batches(self._request_all("reset", payloads), self.spec)

    def step(self, actions: np.ndarray) -> EnvironmentStep:
        """Step all instances concurrently and retain environment order."""
        actions = np.asarray(actions, dtype=np.int64)
        expected = (self.num_envs, self.spec.num_agents)
        if actions.shape != expected:
            raise ValueError(f"actions have shape {actions.shape}, expected {expected}")
        if self._local_env is not None:
            return self._local_env.step(actions[0])
        return stack_steps(self._request_all("step", list(actions)), self.spec)

    def reset_done(self, done: np.ndarray) -> EnvironmentBatch:
        """Reset completed instances concurrently and preserve unfinished observations."""
        done = np.asarray(done, dtype=bool)
        if done.shape != (self.num_envs,):
            raise ValueError(f"done mask has shape {done.shape}, expected {(self.num_envs,)}")
        if self._local_env is not None:
            return self._local_env.reset_done(bool(done[0]))
        return stack_batches(self._request_all("reset_done", [bool(value) for value in done]), self.spec)

    def close(self) -> None:
        """Close the local instance or all worker-hosted instances."""
        if self._local_env is not None:
            self._local_env.close()
            self._local_env = None
        workers, self._workers = self._workers, []
        for worker in workers:
            worker.send_close()
        for worker in workers:
            worker.finish_close()

    def _request_all(self, command: str, payloads: list[Any]) -> list[Any]:
        if len(payloads) != len(self._workers):
            raise ValueError(f"received {len(payloads)} payloads for {len(self._workers)} workers")
        for worker, payload in zip(self._workers, payloads, strict=True):
            worker.send(command, payload)
        results: list[Any] = []
        first_error: RuntimeError | None = None
        for worker in self._workers:
            try:
                results.append(worker.receive("ok"))
            except RuntimeError as error:
                results.append(None)
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error
        return results


class _EnvironmentWorker:
    """Own one spawned environment process and its command pipe."""

    def __init__(self, make_single_env: Callable[[], SingleEnvironment], index: int):
        self.index = index
        context = mp.get_context("spawn")
        self._connection, child_connection = context.Pipe()
        self._process = context.Process(target=_worker_loop, args=(child_connection, make_single_env), daemon=True)
        self._process.start()
        child_connection.close()

    def send(self, command: str, payload: Any) -> None:
        try:
            self._connection.send((command, payload))
        except (BrokenPipeError, EOFError, OSError) as error:
            raise RuntimeError(f"environment worker {self.index} rejected {command!r}: {error}") from error

    def receive(self, expected_status: str) -> Any:
        try:
            status, result = self._connection.recv()
        except (EOFError, OSError) as error:
            raise RuntimeError(f"environment worker {self.index} exited while awaiting {expected_status!r}") from error
        if status == "error":
            raise RuntimeError(f"environment worker {self.index} failed:\n{result}")
        if status != expected_status:
            raise RuntimeError(f"environment worker {self.index} returned status {status!r}, expected {expected_status!r}")
        return result

    def send_close(self) -> None:
        if self._process.is_alive():
            try:
                self.send("close", None)
            except RuntimeError:
                pass

    def finish_close(self) -> None:
        if self._process.is_alive():
            try:
                self.receive("ok")
            except RuntimeError:
                pass
        self._connection.close()
        self._process.join(timeout=5.0)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=5.0)


def _worker_loop(connection, make_single_env: Callable[[], SingleEnvironment]) -> None:
    """Construct one environment and serve commands inside a spawned process."""
    env = None
    try:
        env = make_single_env()
        connection.send(("ready", env.spec))
        while True:
            command, payload = connection.recv()
            if command == "close":
                env.close()
                env = None
                connection.send(("ok", None))
                break
            if command not in {"reset", "step", "reset_done"}:
                raise ValueError(f"unknown worker command {command!r}")
            connection.send(("ok", getattr(env, command)(payload)))
    except Exception:
        try:
            connection.send(("error", traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if env is not None:
            env.close()
        connection.close()


def stack_batches(batches: list[EnvironmentBatch], spec: EnvironmentSpec) -> EnvironmentBatch:
    """Concatenate single-environment observation batches."""
    if not batches:
        raise ValueError("cannot stack an empty environment batch list")
    batch = EnvironmentBatch(
        local=RepresentationBatch(
            vector=np.concatenate([item.local.vector for item in batches], axis=0),
            entities=np.concatenate([item.local.entities for item in batches], axis=0),
            entity_types=np.concatenate([item.local.entity_types for item in batches], axis=0),
            entity_mask=np.concatenate([item.local.entity_mask for item in batches], axis=0),
        ),
        global_state=RepresentationBatch(
            vector=np.concatenate([item.global_state.vector for item in batches], axis=0),
            entities=np.concatenate([item.global_state.entities for item in batches], axis=0),
            entity_types=np.concatenate([item.global_state.entity_types for item in batches], axis=0),
            entity_mask=np.concatenate([item.global_state.entity_mask for item in batches], axis=0),
        ),
        available_actions=np.concatenate([item.available_actions for item in batches], axis=0),
        active_agent_mask=np.concatenate([item.active_agent_mask for item in batches], axis=0),
    )
    batch.validate(len(batches), spec)
    return batch


def stack_steps(steps: list[EnvironmentStep], spec: EnvironmentSpec) -> EnvironmentStep:
    """Concatenate single-environment transition steps."""
    if not steps:
        raise ValueError("cannot stack an empty environment step list")
    step = EnvironmentStep(
        observation=stack_batches([item.observation for item in steps], spec),
        reward=np.concatenate([item.reward for item in steps], axis=0),
        terminated=np.concatenate([item.terminated for item in steps], axis=0),
        truncated=np.concatenate([item.truncated for item in steps], axis=0),
        info=[episode_info for item in steps for episode_info in item.info],
    )
    step.validate(len(steps), spec)
    return step
