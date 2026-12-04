import logging
import threading
import time

logger = logging.getLogger(__name__)

_stop_event = threading.Event()
_thread: threading.Thread | None = None

# How often to tickle the GPU (seconds). 5 s is enough to prevent idle sleep
# without causing any measurable interference with real inference.
_INTERVAL = 5

# How long to wait for the thread to finish on stop() before giving up.
_JOIN_TIMEOUT = 10


def _keepalive_loop(interval: int) -> None:
    """Background loop — runs until _stop_event is set."""
    try:
        import torch

        if not torch.cuda.is_available():
            logger.debug("GPU keep-alive: no CUDA device found, thread exiting.")
            return

        # Allocate the scratch tensor once and reuse it forever.
        # Keeping it on the GPU means every iteration is pure device-side work
        # with no host↔device transfer overhead.
        scratch = torch.zeros(1, device="cuda")
        logger.info(
            "GPU keep-alive started on %s (ping every %ds).",
            torch.cuda.get_device_name(0),
            interval,
        )

        while not _stop_event.wait(timeout=interval):
            try:
                scratch.add_(1.0)
                # Synchronize so the kernel actually executes and the driver
                # registers real activity (without this some drivers skip the op).
                torch.cuda.synchronize()
            except Exception as exc:  # pragma: no cover
                # Non-fatal: log and keep running. The GPU may have been reset
                # (e.g. OOM recovery) — try to reallocate the scratch tensor.
                logger.warning("GPU keep-alive: ping failed (%s), retrying.", exc)
                try:
                    scratch = torch.zeros(1, device="cuda")
                except Exception:
                    pass

        logger.info("GPU keep-alive stopped.")

    except ImportError:
        logger.debug("GPU keep-alive: torch not available, thread exiting.")
    except Exception as exc:  # pragma: no cover
        logger.error("GPU keep-alive thread crashed: %s", exc)


def start(interval: int = _INTERVAL) -> None:
    """
    Start the keep-alive background thread.

    Safe to call multiple times — subsequent calls are no-ops if the thread is
    already running.

    Args:
        interval: Seconds between GPU pings. Default is 5.
    """
    global _thread

    if _thread is not None and _thread.is_alive():
        return  # already running

    _stop_event.clear()
    _thread = threading.Thread(
        target=_keepalive_loop,
        args=(interval,),
        name="gpu-keepalive",
        daemon=True,  # dies automatically when the main process exits
    )
    _thread.start()


def stop() -> None:
    """
    Signal the keep-alive thread to stop and wait for it to finish.

    Safe to call even if the thread was never started.
    """
    global _thread

    _stop_event.set()

    if _thread is not None and _thread.is_alive():
        _thread.join(timeout=_JOIN_TIMEOUT)

    _thread = None
