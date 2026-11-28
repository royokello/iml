"""GPU temperature guard for long training and sampling runs."""

from __future__ import annotations

import subprocess
import time
from collections import deque

THERMAL_BASELINE_STEPS = 20


def gpu_temperature_c() -> int | None:
    """Read the GPU temperature.

    Returns:
        The temperature in Celsius, or None when `nvidia-smi` is missing or
        reports nothing usable.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        return int(result.stdout.splitlines()[0])
    except (ValueError, IndexError):
        return None


class ThermalGovernor:
    """Hold the GPU below a temperature limit by sleeping between steps.

    The cooldown depth is not a constant. It is the measured rise of the
    previous burst: cool by as much as one burst adds, and the next burst ends
    back at the limit. The band therefore adapts to the machine and shrinks on
    its own when the cooling improves.

    The loop also stops early when the temperature stalls. A Newtonian
    cooldown flattens out near ambient, so the last degrees cost more time than
    they buy.
    """

    def __init__(self, limit_c: int, poll_s: float = 4.0, max_wait_s: float = 180.0) -> None:
        """Create the governor.

        Args:
            limit_c: Cooldown starts after a step that ends at or above this
                temperature.
            poll_s: Seconds between temperature reads while cooling.
            max_wait_s: Hard cap on one cooldown, so a broken sensor cannot
                stall the run.

        Raises:
            ValueError: If `poll_s` or `max_wait_s` is not positive.
        """
        if poll_s <= 0:
            raise ValueError(f"--temp-poll must be positive, got {poll_s}.")
        if max_wait_s <= 0:
            raise ValueError(f"--max-temp-wait must be positive, got {max_wait_s}.")
        self.limit_c = limit_c
        self.poll_s = poll_s
        self.max_wait_s = max_wait_s
        self.band: float | None = None
        self.burst_start_c: int | None = None
        self.last_start_c: int | None = None
        self.last_end_c: int | None = None
        self.step_times: deque[float] = deque(maxlen=THERMAL_BASELINE_STEPS)

    @property
    def throttle_ratio(self) -> float | None:
        """Current step time against the fastest step seen.

        Returns:
            The ratio, or None until the baseline window is full. A ratio near
            1.0 means the clock is not being cut, so cooling buys no speed.
        """
        if len(self.step_times) < THERMAL_BASELINE_STEPS:
            return None
        fastest = min(self.step_times)
        return self.step_times[-1] / fastest if fastest > 0 else None

    def cool_if_hot(self, step_seconds: float | None = None) -> float:
        """Cool only when the GPU is at or above the limit.

        Args:
            step_seconds: The duration of the step that just ran. It feeds the
                throttle baseline, so a slow step is visible in the ratio.

        Returns:
            The seconds spent cooling, or 0.0 when the GPU was already cool.
        """
        if step_seconds is not None:
            self.step_times.append(step_seconds)
        temperature_c = gpu_temperature_c()
        if temperature_c is None or temperature_c < self.limit_c:
            return 0.0
        return self.cool()

    def describe(self) -> str:
        """Describe the last cooldown for a log line.

        Returns:
            A short summary with the temperatures, the band, and the step-time
            ratio when the baseline is full.
        """
        band_text = f", band {self.band:.1f}C" if self.band is not None else ""
        ratio = self.throttle_ratio
        ratio_text = f", step x{ratio:.2f} of best" if ratio is not None else ""
        return f"{self.last_start_c}C to {self.last_end_c}C{band_text}{ratio_text}"

    def cool(self) -> float:
        """Sleep until the card can absorb another burst.

        Returns:
            The seconds spent cooling.
        """
        start_c = gpu_temperature_c()
        if start_c is None:
            return 0.0

        if self.burst_start_c is not None:
            rise = max(0.0, float(start_c - self.burst_start_c))
            self.band = rise if self.band is None else 0.7 * self.band + 0.3 * rise

        band = max(self.band or 0.0, self.poll_s * 0.5, 2.0)
        target_c = self.limit_c - band

        begin = time.monotonic()
        previous_c = start_c
        current_c = start_c
        while True:
            time.sleep(self.poll_s)
            current_c = gpu_temperature_c()
            elapsed = time.monotonic() - begin
            if current_c is None:
                break
            if current_c <= target_c:
                break
            if previous_c - current_c <= 0 and elapsed >= 2 * self.poll_s:
                break
            if elapsed >= self.max_wait_s:
                print(f"      thermal: cooldown capped at {self.max_wait_s:.0f}s, still {current_c}C")
                break
            previous_c = current_c

        self.burst_start_c = current_c
        self.last_start_c = start_c
        self.last_end_c = current_c
        return time.monotonic() - begin

